#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NN2026 inclusion pipeline — v3

CHANGES vs v2
-------------
  * NEW CORE CRITERION: a valid 84-day window must contain >= 2 distinct
    tasks, each trained on >= 12 distinct calendar days.
    (The old ">= 12 distinct training days overall" criterion is implied
    by this and has been removed.)
  * WINDOW CHOICE: among ALL 84-day windows that satisfy the criterion,
    pick the one with the most distinct training days ("most overall
    training sessions"; a session = a calendar day with any training).
    Tie-break: latest end date (same convention as v2).
  * STEP 3 VECTORIZED: per-user numpy prefix-sum evaluation of every
    candidate window (no Python inner loops, no per-user sets). Peak
    memory per user is a small (n_days x n_tasks_user) int32 matrix,
    so this is laptop-safe (16 GB).
  * PREFILTER: cheap Polars pass keeps only users satisfying the
    necessary condition ">= 2 tasks with >= 12 distinct days anywhere
    in their history" before the per-user loop runs.
  * TASK FILTER + RE-CHECK ITERATED TO FIXED POINT: dropping users can
    push a task below 100 users, which can drop more users, etc. The
    loop runs until both the task set and the cohort are stable.
  * year_of_birth filter applied consistently in Step 2 AND Step 5
    (in v2 it was applied only during window selection).
  * Output written as CSV and Parquet.

INCLUSION CRITERIA (applied in order)
-------------------------------------
  Definition: a "session" is a calendar day on which the user did any
  training (multiple workouts on one day = one session).

  Step A — Reduce to one row per (uid, training_date, task);
           rows with null year_of_birth excluded throughout.
  Step B — Candidate 84-day windows per user. A window is VALID if it
           contains >= MIN_TASKS (2) distinct tasks, each done on
           >= MIN_DAYS_PER_TASK (12) distinct days inside the window.
  Step C — Among a user's valid windows, choose the one with the most
           distinct training days; tie-break: latest end date.
           Users with no valid window are excluded.
  Step D — Tasks used (>= 1 in-window day) by < MIN_USERS_PER_TASK (100)
           qualifying users are excluded ("any in-window use" counting).
  Step E — Each user must retain >= MIN_TASKS surviving tasks with
           >= MIN_DAYS_PER_TASK in-window days. Steps D+E iterate until
           no further users or tasks drop.

ANALYSIS TRIMMING (separate from inclusion)
-------------------------------------------
  Step F — For each (qualified user, surviving task), keep the first
           MAX_SESS_PER_TASK (12) calendar days the user did that task
           within the chosen window.

OUTPUT
------
  Wide table: one row per user, columns <task>_Sess01 ... <task>_Sess12
  containing the mean difficulty on each ordinal session of that task.
  Note: with the v3 criteria, each user has >= 2 tasks whose 12 ordinal
  sessions are completely filled; other surviving tasks the user touched
  in-window are also included (possibly sparsely filled).

DETERMINISM NOTE
----------------
  Step 1 dedup uses .unique() on the session key, which keeps an
  arbitrary row among duplicates. This is deterministic in outcome only
  if duplicated rows are identical on all payload columns (verified for
  the four NN2026 partitions; re-verify if the input files change).
"""

import os
import gc
import time
from collections import Counter
import numpy as np
import polars as pl
from pathlib import Path

# ============================================================
# CONFIG
# ============================================================
# Directory holding the input files; set NORMTRAIN_DIR or run from that folder
DATA_DIR = Path(os.environ.get("NORMTRAIN_DIR", ".")).resolve()

WINDOW             = 84    # window length in days (inclusive span)
MIN_TASKS          = 2     # >= 2 distinct tasks ...
MIN_DAYS_PER_TASK  = 12    # ... each trained on >= 12 distinct days
MIN_USERS_PER_TASK = 100   # task-level filter (any in-window use)
MAX_SESS_PER_TASK  = 12    # analysis trimming

os.chdir(DATA_DIR)

RAW_PARTS = [
    "0000_part_00.parquet",
    "0000_part_01.parquet",
    "0001_part_00.parquet",
    "0001_part_01.parquet",
]

OUT_TAG  = "v3"
TRAIN    = f"training_df_{OUT_TAG}.parquet"
CFQ      = f"cfq_df_{OUT_TAG}.parquet"
ASMT     = f"assessment_df_{OUT_TAG}.parquet"
QUAL     = f"qualified_users_{OUT_TAG}.parquet"
OUT_CSV  = f"subject_task_difficulty_first12sess_{OUT_TAG}.csv"
OUT_PQ   = f"subject_task_difficulty_first12sess_{OUT_TAG}.parquet"

TARGET = WINDOW - 1   # max allowed (last_day - first_day) inside a window


# ============================================================
# STEP 1 — Split raw parquets by workout_type, with dedup
# ============================================================
print("STEP 1 — split by workout_type ...")
t_step = time.perf_counter()

for wt, op in [("Training", TRAIN), ("CFQ", CFQ), ("Assessment", ASMT)]:
    (
        pl.scan_parquet(RAW_PARTS)
          .filter(pl.col("workout_type") == wt)
          .unique(subset=["uid", "workout_name", "cycleid", "sessionid"])
          .sink_parquet(op)
    )
print(f"   step 1 in {(time.perf_counter()-t_step)/60:.1f} min")
gc.collect()


# ============================================================
# STEP 2 — Day-level slim table + necessary-condition prefilter
# ============================================================
print("STEP 2 — day-level slim table ...")
t_step = time.perf_counter()

day_task = (
    pl.scan_parquet(TRAIN)
      .filter(pl.col("year_of_birth").is_not_null())
      .select([
          pl.col("uid"),
          pl.col("workout_name"),
          pl.col("inserted").cast(pl.Datetime).dt.date().alias("training_date"),
      ])
      .drop_nulls(["training_date", "workout_name"])
      .unique(subset=["uid", "training_date", "workout_name"])
      .collect(engine="streaming")
)
print(f"   rows: {day_task.height:,}   uids: {day_task['uid'].n_unique():,}")

# Prefilter — NECESSARY condition only (window constraint ignored):
# a user can only qualify if >= MIN_TASKS tasks have >= MIN_DAYS_PER_TASK
# distinct days somewhere in their history. Rows are unique per
# (uid, task, day), so pl.len() per (uid, task) == distinct days.
elig_uids = (
    day_task
      .group_by(["uid", "workout_name"])
      .agg(pl.len().alias("n_days"))
      .filter(pl.col("n_days") >= MIN_DAYS_PER_TASK)
      .group_by("uid")
      .agg(pl.len().alias("n_tasks"))
      .filter(pl.col("n_tasks") >= MIN_TASKS)
      .get_column("uid")
)
day_task = day_task.filter(pl.col("uid").is_in(elig_uids))
print(f"   after prefilter: rows: {day_task.height:,}   "
      f"uids: {len(elig_uids):,}")
del elig_uids

day_task = day_task.sort(["uid", "training_date"])
print(f"   step 2 in {(time.perf_counter()-t_step)/60:.1f} min")


# ============================================================
# STEP 3 — Window selection + validity check (vectorized)
# ============================================================
print("STEP 3 — find best valid window per user ...")
t_step = time.perf_counter()

# Encode task as categorical int (uint32 codes instead of strings)
day_task = day_task.with_columns(pl.col("workout_name").cast(pl.Categorical))
task_names = day_task["workout_name"].cat.get_categories().to_list()

# User-row boundaries computed in Polars (avoids a numpy object array
# of uid strings — relevant for the 16 GB machine)
new_user = day_task.select(
    (pl.col("uid") != pl.col("uid").shift(1)).fill_null(True).alias("n")
)["n"].to_numpy()
user_starts = np.concatenate([np.flatnonzero(new_user), [day_task.height]])
n_users = len(user_starts) - 1
uid_list = day_task["uid"].gather(user_starts[:-1]).to_list()  # one str/user
del new_user

date_int = (
    day_task["training_date"].to_numpy()
    .astype("datetime64[D]").view("int64")
)
task_id_arr = day_task["workout_name"].to_physical().to_numpy()
del day_task
gc.collect()


def find_best_window(d_int, task_ids):
    """
    One user's rows, sorted by date; one row per (day, task).

    Evaluates, for every end-day e, the maximal window ending at e with
    span <= TARGET. Any valid window is contained in one of these maximal
    windows (which is then also valid, with >= as many distinct days), so
    restricting the search to them is exact.

    Returns (start_day_int, end_day_int, n_distinct_days,
             {task_code: in-window day count}) or None.
    """
    n = d_int.size

    # Day boundaries within this user's rows
    day_starts = np.concatenate((
        [0], np.flatnonzero(np.diff(d_int)) + 1, [n]
    ))
    n_days = day_starts.size - 1
    if n_days < MIN_DAYS_PER_TASK:
        return None
    unique_d = d_int[day_starts[:-1]]

    # Local task codes for a compact presence matrix
    tl, task_local = np.unique(task_ids, return_inverse=True)
    n_t = tl.size
    if n_t < MIN_TASKS:
        return None

    # Row -> day index
    day_idx = np.repeat(np.arange(n_days), np.diff(day_starts))

    # Presence matrix (rows unique per (day, task)) and prefix sums
    M = np.zeros((n_days, n_t), dtype=np.int32)
    M[day_idx, task_local] = 1
    Cp = np.zeros((n_days + 1, n_t), dtype=np.int32)
    np.cumsum(M, axis=0, out=Cp[1:])

    # For each end-day e: earliest start-day index with span <= TARGET
    starts = np.searchsorted(unique_d, unique_d - TARGET, side="left")

    # Per-task day counts for every maximal window: W[e] = Cp[e+1]-Cp[s(e)]
    W = Cp[1:] - Cp[starts]                       # (n_days, n_t)
    valid = (W >= MIN_DAYS_PER_TASK).sum(axis=1) >= MIN_TASKS
    if not valid.any():
        return None

    # Among valid windows: most distinct days, tie-break latest end date
    days_count = np.arange(n_days) - starts + 1
    score = np.where(valid, days_count, -1)
    e = n_days - 1 - int(np.argmax(score[::-1]))
    s = int(starts[e])

    counts = W[e]
    nz = np.flatnonzero(counts)
    task_counts = {int(tl[j]): int(counts[j]) for j in nz}
    return int(unique_d[s]), int(unique_d[e]), int(days_count[e]), task_counts


user_results = []   # (user_idx, ws_int, we_int, n_days, {task_code: days})
loop_t0      = time.perf_counter()
last_t       = loop_t0
REPORT_EVERY = 10_000

for k in range(n_users):
    rs, re = user_starts[k], user_starts[k + 1]
    res = find_best_window(date_int[rs:re], task_id_arr[rs:re])
    if res is not None:
        user_results.append((k, *res))

    if (k + 1) % REPORT_EVERY == 0:
        now          = time.perf_counter()
        recent_rate  = REPORT_EVERY / (now - last_t)
        overall_rate = (k + 1)      / (now - loop_t0)
        pct          = 100 * (k + 1) / n_users
        eta_min      = (n_users - (k + 1)) / overall_rate / 60
        elapsed_min  = (now - loop_t0) / 60
        print(
            f"   {k+1:>9,}/{n_users:,} ({pct:5.1f}%) | "
            f"recent {recent_rate:>7,.0f} uid/s | "
            f"avg {overall_rate:>7,.0f} uid/s | "
            f"qualifying {len(user_results):>8,} | "
            f"elapsed {elapsed_min:5.1f} min | "
            f"ETA {eta_min:5.1f} min"
        )
        last_t = now

print(f"   step 3 in {(time.perf_counter()-t_step)/60:.1f} min, "
      f"{len(user_results):,} pre-task-filter qualifying users")
del date_int, task_id_arr
gc.collect()


# ============================================================
# STEP 4 — Task filter + user re-check, iterated to fixed point
# ============================================================
print("STEP 4 — task filter + re-check (fixed point) ...")
t_step = time.perf_counter()

active = user_results
surviving = set()
iteration = 0
while True:
    iteration += 1

    # "Any in-window use" counting: a user counts toward every task
    # appearing in their window with >= 1 day.
    users_per_task = Counter()
    for _, _, _, _, tc in active:
        users_per_task.update(tc.keys())
    surviving = {t for t, c in users_per_task.items()
                 if c >= MIN_USERS_PER_TASK}

    # User re-check: >= MIN_TASKS surviving tasks with >= 12 days each
    new_active = [
        r for r in active
        if sum(1 for t, c in r[4].items()
               if t in surviving and c >= MIN_DAYS_PER_TASK) >= MIN_TASKS
    ]
    print(f"   iter {iteration}: tasks {len(surviving):>3} / "
          f"{len(users_per_task):>3}   users {len(new_active):,} / "
          f"{len(active):,}")

    stable = len(new_active) == len(active)
    active = new_active
    if stable:
        break

surviving_tasks = sorted(task_names[t] for t in surviving)
print(f"   surviving tasks: {len(surviving_tasks)}")
print(f"   final qualifying users: {len(active):,}")
print(f"   step 4 in {(time.perf_counter()-t_step)/60:.1f} min")
del user_results
gc.collect()

if not active:
    raise RuntimeError("No users passed inclusion criteria")

# Persist qualified users + their windows
best = pl.DataFrame({
    "uid":             [uid_list[r[0]] for r in active],
    "window_start":    np.array([r[1] for r in active],
                                dtype=np.int64).view("datetime64[D]"),
    "window_end":      np.array([r[2] for r in active],
                                dtype=np.int64).view("datetime64[D]"),
    "n_distinct_days": np.array([r[3] for r in active], dtype=np.int64),
})
best.write_parquet(QUAL)
del active, uid_list
gc.collect()


# ============================================================
# STEP 5 — Daily mean difficulty (qualified users, surviving tasks,
#          in-window; same yob filter as Step 2)
# ============================================================
print("STEP 5 — daily mean difficulty ...")
t_step = time.perf_counter()

daily = (
    pl.scan_parquet(TRAIN)
      .filter(pl.col("year_of_birth").is_not_null())
      .filter(pl.col("workout_name").is_in(surviving_tasks))
      .select([
          "uid", "workout_name", "cycleid", "sessionid",
          pl.col("inserted").cast(pl.Datetime).dt.date().alias("training_date"),
          "meandifficulty",
      ])
      # Session-level dedup, then daily mean per (uid, task, day)
      .group_by(["uid", "workout_name", "cycleid", "sessionid"])
      .agg([
          pl.col("training_date").min(),
          pl.col("meandifficulty").mean(),
      ])
      .group_by(["uid", "workout_name", "training_date"])
      .agg(pl.col("meandifficulty").mean())
      # Restrict to qualified users AND their chosen window
      .join(best.lazy(), on="uid", how="inner")
      .filter(
          (pl.col("training_date") >= pl.col("window_start")) &
          (pl.col("training_date") <= pl.col("window_end"))
      )
      .select(["uid", "workout_name", "training_date", "meandifficulty"])
      .collect(engine="streaming")
)
print(f"   in-window day rows: {daily.height:,}")
print(f"   step 5 in {(time.perf_counter()-t_step)/60:.1f} min")


# ============================================================
# STEP 6 — Trim to first 12 sessions per (user, task) + pivot
# ============================================================
print("STEP 6 — trim + pivot ...")
t_step = time.perf_counter()

trimmed = (
    daily
      .sort(["uid", "workout_name", "training_date"])
      .with_columns(
          pl.int_range(0, pl.len()).over(["uid", "workout_name"])
            .alias("sess_idx")
      )
      .filter(pl.col("sess_idx") < MAX_SESS_PER_TASK)
      .with_columns(
          (pl.col("workout_name") + "_Sess" +
           (pl.col("sess_idx") + 1).cast(pl.Utf8).str.zfill(2)).alias("col")
      )
)
del daily
gc.collect()

# (uid, col) is unique after trimming -> "first" makes the no-op explicit
wide = trimmed.pivot(
    values="meandifficulty",
    index="uid",
    on="col",
    aggregate_function="first",
)
del trimmed
gc.collect()

# Ensure every expected column exists, in consistent order
expected = [
    f"{t}_Sess{s:02d}"
    for t in surviving_tasks
    for s in range(1, MAX_SESS_PER_TASK + 1)
]
for c in expected:
    if c not in wide.columns:
        wide = wide.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))

wide = wide.select(["uid"] + expected)

print(f"   expected cols: {len(expected):,}")
print(f"   actual cols:   {wide.width - 1:,}")
print(f"   final shape:   {wide.shape}")
print(f"   step 6 in {(time.perf_counter()-t_step)/60:.1f} min")

wide.write_csv(OUT_CSV)
wide.write_parquet(OUT_PQ)
print(f"DONE → {OUT_CSV}")
print(f"     → {OUT_PQ}")