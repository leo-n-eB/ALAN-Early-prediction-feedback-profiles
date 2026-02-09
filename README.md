# Early Prediction of Feedback-Seeking Profiles

This repository contains code and data for predicting student feedback-seeking behavior profiles from early keystroke patterns in AI-assisted writing tasks.

## Overview

Students using AI-powered writing feedback tools exhibit distinct behavioral profiles:
- **Final Validators (FV)**: Single late check, using AI to confirm finished work
- **Burst Checkers (BC)**: Frequent rapid checks, potentially gaming the system
- **Iterative Architects (IA)**: Regular spaced checks, intended formative use

This work investigates whether these profiles can be predicted from behavioral patterns observable in the first few minutes of a writing session, enabling early adaptive interventions.

## Features

The prediction pipeline extracts six feature families:

| Family | Features | Description |
|--------|----------|-------------|
| `tlx` | 17 | NASA-TLX cognitive load self-reports from prior sessions |
| `feedback_eval` | 14 | Feedback quality assessments (correctness, efforts, actionable, motivating) |
| `feedback_percep` | 14 | Per-rubric usefulness and understanding votes |
| `keystroke` | 47 | State proportions, event counts, transition counts, derived metrics |
| `markov` | 27 | Transition probability matrix (6×6) and entropy measures |
| `motifs` | Variable | Discriminative sequential patterns via stability selection |

**Behavioral states (5):** writing, Lexical revision, Surface revision, Organisational revision, Meaning-oriented revision

Note: Pauses/breaks are a separate measurement layer that overlaps with activity phases. Pause statistics (pct_pause, n_pause, mean_pause_dur, max_pause_dur, total_pause_time) are computed from this layer, but pause is NOT included in transitions or motifs.

## Installation

```bash
# Clone the repository
git clone .....
cd feedback-user-early-prediction

# Create virtual environment
python -m venv .venv
source .venv/bin/activate 

# Install dependencies
pip install -r requirements.txt
```

### Requirements

- Python 3.9+
- numpy, pandas, scipy, scikit-learn, matplotlib, joblib, pyarrow

## Quick Start

```python
from combined_profile_core_stacked_v9 import ExperimentConfig, run_experiment, plot_results

config = ExperimentConfig(
    time_windows_min=[3, 5, 10],
    experiment_plan={
        "individual": ["keystroke", "tlx", "markov", "motifs"],
        "combined": [["keystroke", "tlx", "markov", "motifs"]],
    },
    tlx_data_path="data/tlx_data.json",
    feedback_eval_path="data/feedback_evaluation.json",
    feedback_percep_path="data/feedback_perception.json",
    n_jobs=-1,
)

results = run_experiment("data/events.parquet", config=config)
plot_results(results)
```

## Data Format

All data files are stored in the `data/` directory in portable formats (Parquet and JSON).

### Behavioral Events (`data/events.parquet`)

All behavioral events (writing, pause, revision) in a flat table:

| Column | Type | Description |
|--------|------|-------------|
| `student_id` | int | Student identifier |
| `text_id` | int | Text/session identifier |
| `event_type` | str | `'writing'`, `'pause'`, or `'revision'` |
| `event_subtype` | str | Revision type (Lexical, Surface, Organisational, Meaning-oriented) or null |
| `start_time` | float | Event start time (seconds) |
| `end_time` | float | Event end time (seconds) |
| `duration` | float | Event duration (seconds) |

### Session Metadata (`data/texts_metadata.parquet`)

Session-level information including AI interaction timestamps:

| Column | Type | Description |
|--------|------|-------------|
| `student_id` | int | Student identifier |
| `text_id` | int | Text/session identifier |
| `total_time` | float | Total session duration (seconds) |
| `n_ai_checks` | int | Number of AI feedback requests |
| `ai_timestamps_ms` | str | JSON array of timestamps in milliseconds |

### NASA-TLX Data (`data/tlx_data.json`)

Self-reported cognitive load from prior sessions:

```json
{
  "data": {
    "92": {
      "0": {"mental": 16, "perf": 16, "effort": 17, "frust": 8, "temp": 14},
      "1": {"mental": 13, "perf": 17, "effort": 18, "frust": 3, "temp": 6}
    }
  }
}
```

Keys: `student_id` → `session_number` → `{mental, perf, effort, frust, temp}` (scale 0-20)

### Feedback Evaluation (`data/feedback_evaluation.json`)

Student assessments of feedback quality from prior sessions:

```json
{
  "92": {
    "0": {"q1": 6, "q2": 7, "q3": 7, "q4": 7},
    "1": {"q1": 3, "q2": 7, "q3": 6, "q4": 6}
  }
}
```

Keys: `student_id` → `session_number` → questions (scale 1-7)
- `q1`: Correctness - "The feedback was correct"
- `q2`: AccountEfforts - "The feedback accounted for my efforts"
- `q3`: Actionable - "The feedback was actionable"
- `q4`: Motivating - "The feedback was motivating"

Session 0 = assessment of feedback from session 1 (given at start of session 2).

### Feedback Perception (`data/feedback_perception.json`)

Per-rubric usefulness and understanding votes:

```json
{
  "92": {
    "0": {
      "Ton": {"useful": false, "not_useful": false, "understood": true, "not_understood": false},
      "Vocabulaire": {"useful": true, "not_useful": false, "understood": true, "not_understood": false},
      "Organisation": {"useful": true, "not_useful": false, "understood": false, "not_understood": false},
      "Argumentation": {"useful": false, "not_useful": true, "understood": true, "not_understood": false},
      "Correction Linguistique": {"useful": true, "not_useful": false, "understood": true, "not_understood": false}
    }
  }
}
```

Keys: `student_id` → `session_number` → `rubric` → `{useful, not_useful, understood, not_understood}`

Rubrics: Ton (tone), Vocabulaire (vocabulary), Organisation, Argumentation, Correction Linguistique (linguistic correction)

If all four booleans are false, the student did not vote on that rubric.

## Configuration

All parameters are centralized in `ExperimentConfig`:

```python
config = ExperimentConfig(
    # Experiment scope
    time_windows_min=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    
    # Feature families to test
    experiment_plan={
        "individual": ["keystroke", "tlx", "markov", "motifs", "feedback_eval", "feedback_percep"],
        "combined": [["keystroke", "tlx", "markov", "motifs"]],
        "stacked": [
            (["keystroke", "tlx", "markov"], ["motifs"]),  # Late fusion
        ],
    },
    
    # Preprocessing: Normalization (applied within each CV fold)
    normalize=True,              # Enable feature normalization
    normalize_method="standard", # 'standard' (z-score), 'minmax' (0-1), 'robust' (median/IQR)
    
    # Preprocessing: Feature selection (applied within each CV fold)
    feature_selection="kbest",   # None, 'variance', 'kbest', or 'rfe'
    k_best=30,                   # For kbest: number of features to keep
    variance_threshold=0.01,     # For variance: minimum variance threshold
    rfe_n_features=20,           # For rfe: target number of features
    
    # Motif mining
    L_max=4,                    # Maximum motif length
    g_max=2,                    # Maximum gap between symbols
    n_bootstrap=100,            # Bootstrap iterations
    stability_threshold=0.5,    # Minimum selection frequency
    
    # Classifier
    classifier="logreg_l1",     # L1-regularized logistic regression
    C=0.1,                      # Regularization strength
    
    # Profile assignment thresholds
    fv_first_check_ratio=0.75,  # FV: first check after 75% of session
    fv_max_checks=1,            # FV: maximum 1 check
    bc_min_checks=4,            # BC: minimum 4 checks
    bc_max_interval_sec=180,    # BC: mean interval < 3 minutes
    
    # External data paths
    tlx_data_path="data/tlx_data.json",
    feedback_eval_path="data/feedback_evaluation.json",
    feedback_percep_path="data/feedback_perception.json",
    
    # Validation
    run_permutation_test=True,
    n_permutations=500,
    
    # Output
    output_path="results.json",
    verbose=True,
    n_jobs=-1,
)
```

## File Structure

```
├── feedback_user_early_prediction.py  # Main module
├── feedback_user_early_prediction.ipynb  # Interactive notebook
├── test_core.py                # Unit tests
├── data/
│   ├── events.parquet          # Behavioral events
│   ├── texts_metadata.parquet  # Session metadata
│   ├── revisions.parquet       # Detailed revision data
│   ├── tlx_data.json           # NASA-TLX self-reports
│   ├── feedback_evaluation.json # Feedback quality assessments
│   └── feedback_perception.json # Per-rubric feedback votes
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT License
└── README.md                   # This file
```

## Methodology

### Cross-Validation

Leave-One-Out (LOO) cross-validation with proper nesting:
- Outer loop: LOO for final evaluation
- Inner loop: Motif mining on training set only (prevents leakage)

### Evaluation Metrics

- **Balanced Accuracy**: Mean per-class recall (handles class imbalance)
- **Macro F1**: Harmonic mean of precision and recall per class
- **MCC**: Matthews Correlation Coefficient (robust to imbalance)

### Fusion Strategies

- **Early fusion**: Concatenate feature families before classification
- **Late fusion (stacking)**: Train separate classifiers, average probabilities

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{author2026feedback,
  title={Early Prediction of Feedback-Seeking Profiles in AI-Assisted Writing},
  author={Author, First and Author, Second},
  booktitle={Proceedings of the International Conference on Educational Data Mining},
  year={2026}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Data collected as part of [PROJECT NAME]
