# learning_dynamics

Analysis code for the manuscript:

> Chakraborty M, Kambeitz J, Wenzel J, Bühner M, Kalbe E, Ophey A\*, Kambeitz-Ilankovic L\*. *A Data-Driven Approach to Uncovering Learning Dynamics and Predictors of Cognitive Change during Cognitive Training.* Manuscript in preparation.
>
> \* contributed equally

The study uses probabilistic principal component analysis (PPCA) to derive latent learning factors from real-world training data of 76,970 users of the NeuroNation platform. It then tests whether these factors predict change in objective cognitive functioning (Raven's Progressive Matrices, RPM) and subjective everyday cognitive functioning (Cognitive Failures Questionnaire, CFQ).

## Contents

| Path | Description |
|---|---|
| `script/NN_inclusion_script_V04.py` | Applies the inclusion criteria, selects one 84-day training window per user and extracts the first 12 sessions of each task |
| `script/NN_mainscript_V03.py` | Descriptives, PPCA, hold-out prediction, factor loadings, regression models and selection analysis |

## Data availability

**This repository contains code only and no user data, so the scripts cannot be run from it alone.** The data are not openly available due to institutional ethical restrictions. They are available from the corresponding authors (Lana Kambeitz-Ilankovic and Anja Ophey, University Hospital Cologne) upon reasonable request.

The main script needs these input files:

| File | Content |
|---|---|
| `subject_task_difficulty_first12sess_v3.csv` | Mean difficulty per user, task and session (from the inclusion script) |
| `selected_windows_v3.csv` | Training window and number of training days per user (CSV version of `qualified_users_v3.parquet` from the inclusion script) |
| `cfq_df_v3.parquet` | CFQ records (from the inclusion script) |
| `assessment_df_v3.parquet` | Cognitive assessment records (from the inclusion script) |
| `yob_info.csv` | Age category per user |
| `taskfeatures_neuronation_20251218.csv` | Expert-rated task features |

## Installation

Requires Python 3.10 or later and git.

```bash
git clone https://github.com/kambeitzlab/learning_dynamics.git
cd learning_dynamics
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This also installs [ppca-lab](https://github.com/kambeitzlab/ppca-lab), the lab's PPCA implementation.

## Usage

Put all input files in one folder and point `NORMTRAIN_DIR` to it. If it is not set, the scripts use the current folder.

```bash
export NORMTRAIN_DIR=/path/to/data

python script/NN_inclusion_script_V04.py   # needs the raw platform export
python script/NN_mainscript_V03.py
```

Results are written to `figures/` and `output/` inside the data folder. Some of the files written to `output/` contain user-level data and must not be shared.

The hold-out prediction is slow. The main script saves its results as `df_obs_alltasks_2026.csv` and `df_wh_alltasks_2026.csv` in `output/` and reuses them in later runs; set `RECOMPUTE_HOLDOUT = True` to recompute them.

## Funding

Supported by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation), project number 589100983.

## License

The code is released under the [MIT License](LICENSE).
