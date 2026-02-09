"""
combined_profile_core.py
========================

Core module for early prediction of feedback-seeking profiles in AI-assisted writing.

This module implements a principled multi-feature approach combining:
- Keystroke aggregates (state proportions, counts, transitions)
- NASA-TLX cognitive load from prior sessions
- Markov transition dynamics
- Discriminative sequential motifs via stability selection

Key methodological choices:
1. Nested cross-validation (LOO outer, motif mining on train only)
2. L1 regularization for interpretable sparse models
3. experiment_plan API for flexible feature family combinations
"""

import json
import pickle
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Set, Optional, Any
from collections import Counter, defaultdict
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# Scikit-learn imports
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import LinearSVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    matthews_corrcoef,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.base import clone
from scipy.stats import entropy

# Parallelization
from joblib import Parallel, delayed

import matplotlib.pyplot as plt


# =============================================================================
# SECTION 1: DATA STRUCTURES
# =============================================================================


@dataclass
class Revision:
    student_id: str
    text_before: str
    revised_text: str
    start_time: float
    end_time: float
    type: str
    sequencing: str
    startpoint: str


@dataclass
class WritingPhase:
    start_time: float
    end_time: float


@dataclass
class Breaks:
    start_time: float
    end_time: float


@dataclass
class Text:
    text_id: int
    exercise_id: str
    end_time: float
    total_time: float
    student_id: str
    session: int
    content: str
    scores: Dict[str, float]
    feedbacks_quality: Dict[str, tuple]
    feedback_revision: List[Dict]
    revisions: List[Revision]
    writing_phases: List[WritingPhase]
    breaks: List[Breaks]
    max_size_reached: bool
    been_annotated: bool
    mode_list: List[str]
    time_revision: float
    time_writing: float
    time_break: float
    ai_correction_timestamps: List[float]
    state_of_text_when_ai_correction: List[str]
    instructions: str
    introduction: str
    conclusion: str


# Register for unpickling
import sys

sys.modules["__main__"].Text = Text
sys.modules["__main__"].Revision = Revision
sys.modules["__main__"].WritingPhase = WritingPhase
sys.modules["__main__"].Breaks = Breaks


@dataclass
class TimedEvent:
    """A single behavioral event with timestamp."""

    time: float  # Start time in seconds
    duration: float  # Duration in seconds
    state: str  # Behavioral state


# Mapping from raw states to symbols for motif mining
STATE_TO_SYMBOL = {
    "writing": "W",
    "Surface": "S",
    "Lexical": "L",
    "Organisational": "O",
    "Meaning-oriented": "M",
}

# List of states for feature indexing (5 states - pauses excluded as they overlap with other phases)
STATE_NAMES = [
    "writing",
    "Lexical",
    "Surface",
    "Organisational",
    "Meaning-oriented",
]
N_STATES = len(STATE_NAMES)


# =============================================================================
# SECTION 2: CONFIGURATION
# =============================================================================


@dataclass
class SensitivityConfig:
    """
    Configuration for parameter sensitivity analysis.

    Uses ONE-AT-A-TIME (OAT) analysis:
    - Fix all parameters at baseline values
    - Vary one parameter through its range
    - Repeat for each parameter

    If results swing wildly -> concerning, possibly overfitted
    If results are stable -> robust, findings not parameter-dependent
    """

    baseline_L_max: int = 4
    baseline_g_max: int = 2
    baseline_stability_threshold: float = 0.5
    baseline_C: float = 0.1
    baseline_n_bootstrap: int = 50

    L_max_values: List[int] = field(default_factory=lambda: [2, 3, 4, 5])
    g_max_values: List[int] = field(default_factory=lambda: [0, 1, 2, 3])
    stability_threshold_values: List[float] = field(
        default_factory=lambda: [0.3, 0.5, 0.7, 0.9]
    )
    C_values: List[float] = field(default_factory=lambda: [0.01, 0.1, 1.0])

    # Test at a single representative window (saves computation)
    test_window_min: int = 5

    # Which feature families to test sensitivity for
    test_families: List[str] = field(
        default_factory=lambda: ["keystroke", "tlx", "markov", "motifs"]
    )


@dataclass
class ExperimentConfig:
    """
    Central configuration for the experiment.

    All configurable parameters are here - no magic numbers elsewhere.

    Feature families available:
      'keystroke' - State proportions, counts, transitions (58 features)
      'tlx'       - NASA-TLX cognitive load from prior sessions (17 features)
      'markov'    - Transition probabilities and entropy (38 features)
      'motifs'    - Data-driven sequential patterns (variable count)

    experiment_plan structure:
      'individual': List[str] - Test each family alone
      'combined': List[List[str]] - Test combinations (early fusion)
      'stacked': List[Tuple[List[str], List[str]]] - Test late fusion
    """

    # =========================================================================
    # EXPERIMENT SCOPE
    # =========================================================================

    time_windows_min: List[int] = field(
        default_factory=lambda: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    )

    experiment_plan: Dict[str, Any] = field(
        default_factory=lambda: {
            "individual": ["keystroke", "tlx", "markov", "motifs"],
            "combined": [
                ["keystroke", "tlx", "markov", "motifs"],
            ],
            "stacked": [
                (["keystroke", "tlx", "markov"], ["motifs"]),
            ],
        }
    )

    # =========================================================================
    # MOTIF MINING PARAMETERS
    # =========================================================================

    L_max: int = 4  # Maximum motif length
    g_max: int = 2  # Maximum gap between consecutive symbols
    tempo_mode: str = "none"  # 'none', 'binary', or 'ternary'

    n_bootstrap: int = 100  # Bootstrap iterations for stability selection
    top_k_per_bootstrap: int = 15  # Top K patterns per bootstrap
    stability_threshold: float = 0.5  # Minimum selection frequency

    min_pos_coverage: Dict[str, int] = field(
        default_factory=lambda: {"FV": 2, "BC": 2, "IA": 4}
    )

    # =========================================================================
    # CLASSIFIER PARAMETERS
    # =========================================================================

    # Classifier options:
    #   'logreg_l1'  - L1-regularized logistic regression (sparse, interpretable)
    #   'logreg_l2'  - L2-regularized logistic regression (ridge penalty)
    #   'ridge'      - Ridge classifier (L2-regularized least squares)
    #   'linear_svm' - Linear Support Vector Machine
    #   'lda'        - Linear Discriminant Analysis
    #   'naive_bayes'- Gaussian Naive Bayes
    #   'both'       - Compare logreg_l1 and naive_bayes, pick best per fold
    classifier: str = "naive_bayes"  # See options above
    C: float = 0.1  # Regularization strength (smaller = more regularization)
    max_iter: int = 2000
    class_weight: str = "balanced"
    var_smoothing: float = 1e-9  # For Naive Bayes

    # =========================================================================
    # STACKING (LATE FUSION) PARAMETERS
    # =========================================================================

    stacking_method: str = "averaging"  # 'meta_learner' or 'averaging'
    stacking_meta_C: float = 0.01

    # =========================================================================
    # STATISTICAL VALIDATION
    # =========================================================================

    run_permutation_test: bool = False
    n_permutations: int = 500
    skip_permutation_if_mcc_nonpositive: bool = True

    # =========================================================================
    # OUTPUT
    # =========================================================================

    output_path: Optional[str] = None  # If set, save results to this path
    verbose: bool = True
    random_seed: int = 42

    # =========================================================================
    # PARALLELIZATION
    # =========================================================================

    n_jobs: int = 1  # -1 = all cores, 1 = sequential

    # =========================================================================
    # PROFILE ASSIGNMENT THRESHOLDS
    # =========================================================================
    # These define how feedback-seeking profiles (FV, BC, IA) are assigned
    # based on AI feedback request patterns.

    # Final Validator (FV): Single check in the final portion of the session
    fv_first_check_ratio: float = (
        0.75  # First check must be after this fraction of session
    )
    fv_max_checks: int = 1  # Maximum number of checks for FV classification

    # Burst Checker (BC): Frequent checks with short intervals (gaming behavior)
    bc_min_checks: int = 4  # Minimum checks to qualify as BC
    bc_max_interval_sec: float = 180.0  # Mean interval must be below this (3 minutes)

    # Iterative Architect (IA): Default category for other AI users

    # =========================================================================
    # PREPROCESSING: NORMALIZATION
    # =========================================================================
    # Normalization is applied within each CV fold (fit on train, transform test)
    # to prevent data leakage.

    normalize: bool = True  # Whether to normalize features
    normalize_method: str = (
        "standard"  # 'standard' (z-score), 'minmax' (0-1), 'robust' (median/IQR)
    )

    # =========================================================================
    # PREPROCESSING: FEATURE SELECTION
    # =========================================================================
    # Feature selection is applied within each CV fold (fit on train, transform test)
    # to prevent data leakage. Helps with curse of dimensionality (N=36, features=141+)

    feature_selection: Optional[str] = None  # None, 'variance', 'kbest', 'rfe'

    # Variance threshold: remove features with variance below this (after normalization)
    variance_threshold: float = 0.01

    # SelectKBest: number of features to keep (uses mutual_info_classif)
    k_best: int = 30

    # RFE: number of features to select via recursive feature elimination
    rfe_n_features: int = 20
    rfe_step: int = 5  # Number of features to remove at each step

    # =========================================================================
    # EXTERNAL DATA
    # =========================================================================

    tlx_data: Optional[Dict[int, Dict[int, Dict[str, float]]]] = None
    tlx_data_path: Optional[str] = None  # Path to tlx_data.json

    feedback_eval_data: Optional[Dict] = None
    feedback_eval_path: Optional[str] = None  # Path to feedback_evaluation.json

    feedback_percep_data: Optional[Dict] = None
    feedback_percep_path: Optional[str] = None  # Path to feedback_perception.json

    def __post_init__(self):
        """Validate configuration after initialization."""
        valid_families = {
            "keystroke",
            "tlx",
            "markov",
            "motifs",
            "feedback_eval",
            "feedback_percep",
        }

        plan = self.experiment_plan
        if not isinstance(plan, dict):
            raise ValueError("experiment_plan must be a dict")

        if "individual" in plan:
            for fam in plan["individual"]:
                if fam not in valid_families:
                    raise ValueError(f"Invalid family in 'individual': {fam}")

        if "combined" in plan:
            for combo in plan["combined"]:
                if not isinstance(combo, (list, tuple)):
                    raise ValueError(f"'combined' entry must be list: {combo}")
                for fam in combo:
                    if fam not in valid_families:
                        raise ValueError(f"Invalid family in 'combined': {fam}")

        if "stacked" in plan:
            for stack_cfg in plan["stacked"]:
                if not isinstance(stack_cfg, (list, tuple)) or len(stack_cfg) != 2:
                    raise ValueError(
                        f"'stacked' entry must be (base_a, base_b): {stack_cfg}"
                    )
                for fam in stack_cfg[0] + stack_cfg[1]:
                    if fam not in valid_families:
                        raise ValueError(f"Invalid family in 'stacked': {fam}")

        if self.classifier not in {
            "logreg_l1",
            "naive_bayes",
            "logreg_l2",
            "linear_svm",
            "ridge",
            "lda",
        }:
            raise ValueError(f"Invalid classifier: {self.classifier}")

        if self.stacking_method not in {"meta_learner", "averaging"}:
            raise ValueError(f"Invalid stacking_method: {self.stacking_method}")

        if self.tempo_mode not in {"none", "binary", "ternary"}:
            raise ValueError(f"Invalid tempo_mode: {self.tempo_mode}")

    def get_experiment_names(self) -> List[str]:
        """Get list of all experiment names that will be run."""
        names = []
        plan = self.experiment_plan

        for fam in plan.get("individual", []):
            names.append(fam)

        for combo in plan.get("combined", []):
            names.append("+".join(combo))

        for base_a, base_b in plan.get("stacked", []):
            names.append(f"{'+'.join(base_a)}|{'+'.join(base_b)}")

        return names


# =============================================================================
# SECTION 3: TLX DATA LOADING
# =============================================================================


def load_tlx_data(path: str) -> Dict[int, Dict[int, Dict[str, float]]]:
    """
    Load NASA-TLX data from JSON file.

    Args:
        path: Path to tlx_data.json

    Returns:
        Dict mapping student_id -> session -> dimension -> value
    """
    with open(path, "r") as f:
        raw = json.load(f)

    # Convert string keys to integers
    data = {}
    for student_id_str, sessions in raw["data"].items():
        student_id = int(student_id_str)
        data[student_id] = {}
        for session_str, values in sessions.items():
            session = int(session_str)
            data[student_id][session] = values

    return data


# Default TLX data path (relative to module)
_DEFAULT_TLX_PATH = Path(__file__).parent / "tlx_data.json"
_TLX_DATA_CACHE: Optional[Dict] = None


def get_tlx_data(config: ExperimentConfig) -> Dict[int, Dict[int, Dict[str, float]]]:
    """Get TLX data from config or load from file."""
    global _TLX_DATA_CACHE

    if config.tlx_data is not None:
        return config.tlx_data

    if config.tlx_data_path is not None:
        return load_tlx_data(config.tlx_data_path)

    # Try default path
    if _DEFAULT_TLX_PATH.exists():
        if _TLX_DATA_CACHE is None:
            _TLX_DATA_CACHE = load_tlx_data(str(_DEFAULT_TLX_PATH))
        return _TLX_DATA_CACHE

    raise FileNotFoundError(
        f"TLX data not found. Provide via config.tlx_data, config.tlx_data_path, "
        f"or place tlx_data.json at {_DEFAULT_TLX_PATH}"
    )


# Default paths for feedback data
_DEFAULT_FEEDBACK_EVAL_PATH = Path(__file__).parent / "feedback_evaluation.json"
_DEFAULT_FEEDBACK_PERCEP_PATH = Path(__file__).parent / "feedback_perception.json"
_FEEDBACK_EVAL_CACHE: Optional[Dict] = None
_FEEDBACK_PERCEP_CACHE: Optional[Dict] = None


def get_feedback_eval_data(config: ExperimentConfig) -> Dict:
    """Get feedback evaluation data from config or load from file."""
    global _FEEDBACK_EVAL_CACHE

    if config.feedback_eval_data is not None:
        return config.feedback_eval_data

    if config.feedback_eval_path is not None:
        return load_feedback_eval_data(config.feedback_eval_path)

    if _DEFAULT_FEEDBACK_EVAL_PATH.exists():
        if _FEEDBACK_EVAL_CACHE is None:
            _FEEDBACK_EVAL_CACHE = load_feedback_eval_data(
                str(_DEFAULT_FEEDBACK_EVAL_PATH)
            )
        return _FEEDBACK_EVAL_CACHE

    # Return empty dict if not available (optional feature)
    return {}


def get_feedback_percep_data(config: ExperimentConfig) -> Dict:
    """Get feedback perception data from config or load from file."""
    global _FEEDBACK_PERCEP_CACHE

    if config.feedback_percep_data is not None:
        return config.feedback_percep_data

    if config.feedback_percep_path is not None:
        return load_feedback_percep_data(config.feedback_percep_path)

    if _DEFAULT_FEEDBACK_PERCEP_PATH.exists():
        if _FEEDBACK_PERCEP_CACHE is None:
            _FEEDBACK_PERCEP_CACHE = load_feedback_percep_data(
                str(_DEFAULT_FEEDBACK_PERCEP_PATH)
            )
        return _FEEDBACK_PERCEP_CACHE

    # Return empty dict if not available (optional feature)
    return {}


# =============================================================================
# SECTION 4: EVENT EXTRACTION AND PREPROCESSING
# =============================================================================


def extract_timed_events(text_obj: Text) -> List[TimedEvent]:
    """
    Extract activity events from a Text object.

    Returns chronologically sorted list of events with:
    - time: when it started
    - duration: how long it lasted
    - state: behavioral state (writing or revision type)

    Note: Pauses/breaks are NOT included here as they overlap with writing and
    revision phases. Use extract_pause_events() to get pause events separately.
    """
    events = []

    # Writing phases
    for wp in text_obj.writing_phases:
        events.append(
            TimedEvent(
                time=wp.start_time,
                duration=wp.end_time - wp.start_time,
                state="writing",
            )
        )

    # Revisions (by type)
    for rev in text_obj.revisions:
        rev_type = rev.type if rev.type in STATE_TO_SYMBOL else "Surface"
        events.append(
            TimedEvent(
                time=rev.start_time,
                duration=rev.end_time - rev.start_time,
                state=rev_type,
            )
        )

    # Sort chronologically
    events.sort(key=lambda e: e.time)

    return events


def extract_pause_events(text_obj: Text) -> List[TimedEvent]:
    """
    Extract pause events from a Text object.

    Returns chronologically sorted list of pause events.

    Pauses are a separate measurement layer that overlaps with activity events
    (writing and revisions). They should NOT be mixed into the activity stream
    but are used separately for pause statistics.
    """
    pause_events = []

    for br in text_obj.breaks:
        pause_events.append(
            TimedEvent(
                time=br.start_time, duration=br.end_time - br.start_time, state="pause"
            )
        )

    pause_events.sort(key=lambda e: e.time)
    return pause_events


def truncate_events_to_window(
    events: List[TimedEvent], window_sec: float
) -> List[TimedEvent]:
    """Keep only events starting within the time window."""
    if not events:
        return []
    t0 = events[0].time
    return [e for e in events if (e.time - t0) < window_sec]


def events_to_symbols(events: List[TimedEvent], tempo_mode: str = "none") -> List[str]:
    """
    Convert events to symbol sequence for motif mining.

    tempo_mode:
      - 'none': Just state symbols (W, S, L, O, M)
      - 'binary': State + _FAST or _SLOW suffix
      - 'ternary': State + _FAST, _MED, or _SLOW suffix

    Note: Uses 5 symbols (writing + 4 revision types). Pauses are excluded.
    """
    if not events:
        return []

    symbols = []

    if tempo_mode == "none":
        for e in events:
            sym = STATE_TO_SYMBOL.get(e.state, "?")
            symbols.append(sym)
    else:
        # Compute duration thresholds
        durations = [e.duration for e in events]
        if tempo_mode == "binary":
            median_dur = np.median(durations)
            for e in events:
                base = STATE_TO_SYMBOL.get(e.state, "?")
                suffix = "_FAST" if e.duration < median_dur else "_SLOW"
                symbols.append(base + suffix)
        elif tempo_mode == "ternary":
            p33, p66 = np.percentile(durations, [33, 66])
            for e in events:
                base = STATE_TO_SYMBOL.get(e.state, "?")
                if e.duration < p33:
                    suffix = "_FAST"
                elif e.duration < p66:
                    suffix = "_MED"
                else:
                    suffix = "_SLOW"
                symbols.append(base + suffix)

    return symbols


def assign_profile(
    text_obj: Text,
    fv_first_check_ratio: float = 0.75,
    fv_max_checks: int = 1,
    bc_min_checks: int = 4,
    bc_max_interval_sec: float = 180.0,
) -> str:
    """
    Assign feedback-seeking profile based on AI interaction patterns.

    Profiles:
    - Non-User: No AI feedback requests
    - FV (Final Validator): Single check in final portion of session
    - BC (Burst Checker): Frequent checks with short intervals (gaming behavior)
    - IA (Iterative Architect): Intended formative use pattern (default for AI users)

    Args:
        text_obj: Text object with AI interaction data
        fv_first_check_ratio: First check must be after this fraction of session for FV
        fv_max_checks: Maximum checks allowed for FV classification
        bc_min_checks: Minimum checks required for BC classification
        bc_max_interval_sec: Maximum mean interval (seconds) for BC classification

    Returns:
        Profile string: "Non-User", "FV", "BC", or "IA"
    """
    total_time = text_obj.total_time if text_obj.total_time else 1
    ai_timestamps = sorted(text_obj.ai_correction_timestamps)
    num_checks = len(ai_timestamps)

    if num_checks == 0:
        return "Non-User"

    first_check_ratio = (ai_timestamps[0] / 1000) / total_time

    avg_interval = float("inf")
    if num_checks > 1:
        intervals = np.diff([t / 1000 for t in ai_timestamps])
        avg_interval = np.mean(intervals)

    # Final Validator: late single check
    if first_check_ratio > fv_first_check_ratio and num_checks <= fv_max_checks:
        return "FV"
    # Burst Checker: many rapid checks
    elif num_checks >= bc_min_checks and avg_interval < bc_max_interval_sec:
        return "BC"
    # Iterative Architect: default for AI users
    else:
        return "IA"


# =============================================================================
# SECTION 5: FEATURE EXTRACTION - KEYSTROKE AGGREGATES
# =============================================================================


def compute_keystroke_features(
    events: List[TimedEvent],
    window_sec: float,
    pause_events: List[TimedEvent] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Compute KEYSTROKE AGGREGATES feature family.

    Features:
    - A1: State time proportions (6 features: 5 activity + 1 pause)
    - A2: Event counts per state (6 features: 5 activity + 1 pause)
    - A3: Writing burst statistics (3 features)
    - A4: Pause statistics (3 features)
    - A5: All transition counts (25 features = 5x5 activity state pairs)
    - A6: Derived metrics (4 features)

    Total: 47 features

    Args:
        events: Activity events (writing + revisions)
        window_sec: Time window in seconds
        pause_events: Pause events (separate layer, optional)

    Note: Pauses are computed from a separate layer that overlaps with activity.
    Transitions only count activity state changes (no pause transitions).
    """
    events = truncate_events_to_window(events, window_sec)

    # Also truncate pause events if provided
    if pause_events:
        pause_events = truncate_events_to_window(pause_events, window_sec)
    else:
        pause_events = []

    features = []
    names = []

    if len(events) < 2:
        return np.zeros(47), _get_keystroke_feature_names()

    # Compute activity durations
    state_durations = {s: 0.0 for s in STATE_NAMES}
    for e in events:
        if e.state in state_durations:
            state_durations[e.state] += e.duration

    activity_dur = sum(state_durations.values())

    # Compute pause duration
    pause_dur = sum(e.duration for e in pause_events)

    # Total duration includes both activity and pause time
    total_dur = activity_dur + pause_dur

    # A1. State proportions (5 activity states + 1 pause)
    for state in STATE_NAMES:
        prop = state_durations[state] / total_dur if total_dur > 0 else 0.0
        features.append(prop)
        names.append(f"pct_{state}")

    # Pause proportion
    features.append(pause_dur / total_dur if total_dur > 0 else 0.0)
    names.append("pct_pause")

    # A2. Event counts (5 activity states + 1 pause)
    for state in STATE_NAMES:
        count = len([e for e in events if e.state == state])
        features.append(count)
        names.append(f"n_{state}")

    # Pause count
    features.append(len(pause_events))
    names.append("n_pause")

    # A3. Writing burst statistics
    writing_events = [e for e in events if e.state == "writing"]
    if writing_events:
        durations = [e.duration for e in writing_events]
        features.extend(
            [
                np.mean(durations),
                np.max(durations),
                np.std(durations) if len(durations) > 1 else 0,
            ]
        )
    else:
        features.extend([0.0, 0.0, 0.0])
    names.extend(["mean_writing_dur", "max_writing_dur", "std_writing_dur"])

    # A4. Pause statistics (from separate pause layer)
    if pause_events:
        durations = [e.duration for e in pause_events]
        features.extend([np.mean(durations), np.max(durations), sum(durations)])
    else:
        features.extend([0.0, 0.0, 0.0])
    names.extend(["mean_pause_dur", "max_pause_dur", "total_pause_time"])

    # A5. ALL transition counts (5x5 = 25 transitions, activity only)
    trans_counts = Counter()
    for i in range(len(events) - 1):
        trans_counts[(events[i].state, events[i + 1].state)] += 1

    for from_state in STATE_NAMES:
        for to_state in STATE_NAMES:
            features.append(trans_counts.get((from_state, to_state), 0))
            names.append(f"trans_{from_state[:3]}_{to_state[:3]}")

    # A6. Derived metrics
    features.append(len(events) / (total_dur / 60) if total_dur > 0 else 0)
    names.append("transitions_per_min")

    t0 = events[0].time if events else 0
    time_to_meaning = window_sec
    for e in events:
        if e.state == "Meaning-oriented":
            time_to_meaning = e.time - t0
            break
    features.append(time_to_meaning)
    names.append("time_to_first_meaning")

    all_durations = [e.duration for e in events]
    if len(all_durations) > 1 and np.mean(all_durations) > 0:
        features.append(np.std(all_durations) / np.mean(all_durations))
    else:
        features.append(0.0)
    names.append("duration_cv")

    total_rev_time = sum(
        e.duration
        for e in events
        if e.state in ["Lexical", "Surface", "Organisational", "Meaning-oriented"]
    )
    features.append(total_rev_time / total_dur if total_dur > 0 else 0)
    names.append("revision_ratio")

    return np.array(features), names


def _get_keystroke_feature_names() -> List[str]:
    """Return keystroke feature names (47 features)."""
    names = []

    # A1: State proportions (5 activity states + 1 pause)
    for state in STATE_NAMES:
        names.append(f"pct_{state}")
    names.append("pct_pause")

    # A2: Event counts (5 activity states + 1 pause)
    for state in STATE_NAMES:
        names.append(f"n_{state}")
    names.append("n_pause")

    # A3: Writing burst stats
    names.extend(["mean_writing_dur", "max_writing_dur", "std_writing_dur"])

    # A4: Pause stats (from separate pause layer)
    names.extend(["mean_pause_dur", "max_pause_dur", "total_pause_time"])

    # A5: All transitions (5x5 = 25, activity only)
    for from_state in STATE_NAMES:
        for to_state in STATE_NAMES:
            names.append(f"trans_{from_state[:3]}_{to_state[:3]}")

    # A6: Derived
    names.extend(
        [
            "transitions_per_min",
            "time_to_first_meaning",
            "duration_cv",
            "revision_ratio",
        ]
    )

    return names


# =============================================================================
# SECTION 6: FEATURE EXTRACTION - TLX COGNITIVE LOAD
# =============================================================================


def compute_tlx_features(
    student_id: int, tlx_data: Dict[int, Dict[int, Dict[str, float]]] = None
) -> Tuple[List[float], List[str]]:
    """
    Compute TLX COGNITIVE LOAD feature family.

    Features from NASA-TLX self-reports across prior sessions:
    - Mean of each dimension across sessions (5 features)
    - Most recent session values (5 features)
    - Change from first to last session (5 features)
    - Composite cognitive load (1 feature)
    - Performance variance (1 feature)

    Total: 17 features
    """
    dims = ["mental", "perf", "effort", "frust", "temp"]
    features = []
    names = []

    if tlx_data is None or student_id not in tlx_data:
        # Return zeros if no TLX data available
        return [0.0] * 17, _get_tlx_feature_names()

    sessions = tlx_data[student_id]
    if not sessions:
        return [0.0] * 17, _get_tlx_feature_names()

    # Collect values across sessions
    all_vals = {d: [] for d in dims}
    for sess_num, sess_data in sessions.items():
        for k in dims:
            all_vals[k].append(sess_data[k])

    # Mean across sessions
    for d in dims:
        features.append(np.mean(all_vals[d]))
        names.append(f"tlx_mean_{d}")

    # Most recent session
    max_sess = max(sessions.keys())
    for d in dims:
        features.append(sessions[max_sess][d])
        names.append(f"tlx_recent_{d}")

    # Change from first to last
    if len(sessions) > 1:
        min_sess = min(sessions.keys())
        for d in dims:
            features.append(sessions[max_sess][d] - sessions[min_sess][d])
            names.append(f"tlx_change_{d}")
    else:
        for d in dims:
            features.append(0.0)
            names.append(f"tlx_change_{d}")

    # Composite load (excluding performance)
    features.append((features[0] + features[2] + features[3] + features[4]) / 4)
    names.append("tlx_composite_load")

    # Performance variance
    features.append(np.std(all_vals["perf"]) if len(all_vals["perf"]) > 1 else 0)
    names.append("tlx_perf_variance")

    return features, names


def _get_tlx_feature_names() -> List[str]:
    """Return TLX feature names (17 features)."""
    dims = ["mental", "perf", "effort", "frust", "temp"]
    names = []
    for d in dims:
        names.append(f"tlx_mean_{d}")
    for d in dims:
        names.append(f"tlx_recent_{d}")
    for d in dims:
        names.append(f"tlx_change_{d}")
    names.extend(["tlx_composite_load", "tlx_perf_variance"])
    return names


# =============================================================================
# SECTION 6b: FEATURE EXTRACTION - FEEDBACK EVALUATION
# =============================================================================

# Questions in feedback_evaluation.json:
# q1: Correctness - "The feedback was correct"
# q2: AccountEfforts - "The feedback accounted for my efforts"
# q3: Actionable - "The feedback was actionable"
# q4: Motivating - "The feedback was motivating"
# Scale: 1-7 Likert

FEEDBACK_EVAL_QUESTIONS = ["q1", "q2", "q3", "q4"]
FEEDBACK_EVAL_LABELS = {
    "q1": "correctness",
    "q2": "efforts",
    "q3": "actionable",
    "q4": "motivating",
}


def load_feedback_eval_data(path: str) -> Dict[int, Dict[int, Dict[str, float]]]:
    """
    Load feedback evaluation data from JSON file.

    Args:
        path: Path to feedback_evaluation.json

    Returns:
        Dict mapping student_id -> session -> question -> value (1-7)
    """
    with open(path, "r") as f:
        raw = json.load(f)

    data = {}
    for student_id_str, sessions in raw.items():
        student_id = int(student_id_str)
        data[student_id] = {}
        for session_str, values in sessions.items():
            if values and isinstance(values, dict):
                session = int(session_str)
                # Filter out non-question keys like "saved_text_id"
                data[student_id][session] = {
                    k: v
                    for k, v in values.items()
                    if k in FEEDBACK_EVAL_QUESTIONS
                    and v is not None
                    and not (isinstance(v, float) and np.isnan(v))
                }

    return data


def compute_feedback_eval_features(
    student_id: int, feedback_eval_data: Dict[int, Dict[int, Dict[str, float]]] = None
) -> Tuple[List[float], List[str]]:
    """
    Compute FEEDBACK EVALUATION feature family.

    Features from feedback quality assessments across prior sessions:
    - Mean of each question across sessions (4 features)
    - Most recent session values (4 features)
    - Change from first to last session (4 features)
    - Overall satisfaction composite (1 feature)
    - Response consistency/variance (1 feature)

    Total: 14 features
    """
    questions = FEEDBACK_EVAL_QUESTIONS
    labels = FEEDBACK_EVAL_LABELS
    features = []
    names = []

    if feedback_eval_data is None or student_id not in feedback_eval_data:
        return [0.0] * 14, _get_feedback_eval_feature_names()

    sessions = feedback_eval_data[student_id]
    if not sessions:
        return [0.0] * 14, _get_feedback_eval_feature_names()

    # Collect values across sessions
    all_vals = {q: [] for q in questions}
    for sess_num, sess_data in sessions.items():
        for q in questions:
            if q in sess_data:
                all_vals[q].append(sess_data[q])

    # Mean across sessions
    for q in questions:
        val = np.mean(all_vals[q]) if all_vals[q] else 0.0
        features.append(val)
        names.append(f"fbeval_mean_{labels[q]}")

    # Most recent session
    if sessions:
        max_sess = max(sessions.keys())
        for q in questions:
            val = sessions[max_sess].get(q, 0.0)
            features.append(val if val else 0.0)
            names.append(f"fbeval_recent_{labels[q]}")
    else:
        for q in questions:
            features.append(0.0)
            names.append(f"fbeval_recent_{labels[q]}")

    # Change from first to last
    if len(sessions) > 1:
        min_sess = min(sessions.keys())
        max_sess = max(sessions.keys())
        for q in questions:
            first_val = sessions[min_sess].get(q, 0) or 0
            last_val = sessions[max_sess].get(q, 0) or 0
            features.append(last_val - first_val)
            names.append(f"fbeval_change_{labels[q]}")
    else:
        for q in questions:
            features.append(0.0)
            names.append(f"fbeval_change_{labels[q]}")

    # Composite satisfaction (mean of all questions)
    all_scores = [v for vals in all_vals.values() for v in vals]
    features.append(np.mean(all_scores) if all_scores else 0.0)
    names.append("fbeval_composite")

    # Response variance (consistency)
    features.append(np.std(all_scores) if len(all_scores) > 1 else 0.0)
    names.append("fbeval_variance")

    return features, names


def _get_feedback_eval_feature_names() -> List[str]:
    """Return feedback evaluation feature names (14 features)."""
    labels = FEEDBACK_EVAL_LABELS
    questions = FEEDBACK_EVAL_QUESTIONS
    names = []
    for q in questions:
        names.append(f"fbeval_mean_{labels[q]}")
    for q in questions:
        names.append(f"fbeval_recent_{labels[q]}")
    for q in questions:
        names.append(f"fbeval_change_{labels[q]}")
    names.extend(["fbeval_composite", "fbeval_variance"])
    return names


# =============================================================================
# SECTION 6c: FEATURE EXTRACTION - FEEDBACK PERCEPTION
# =============================================================================

# Rubrics in feedback_perception.json:
# Ton, Vocabulaire, Organisation, Argumentation, Correction Linguistique
# Each has: useful, not_useful, understood, not_understood (booleans)

FEEDBACK_PERCEP_RUBRICS = [
    "Ton",
    "Vocabulaire",
    "Organisation",
    "Argumentation",
    "Correction Linguistique",
]
FEEDBACK_PERCEP_RUBRIC_SHORT = {
    "Ton": "ton",
    "Vocabulaire": "vocab",
    "Organisation": "org",
    "Argumentation": "arg",
    "Correction Linguistique": "ling",
}


def load_feedback_percep_data(
    path: str,
) -> Dict[int, Dict[int, Dict[str, Dict[str, bool]]]]:
    """
    Load feedback perception data from JSON file.

    Args:
        path: Path to feedback_perception.json

    Returns:
        Dict mapping student_id -> session -> rubric -> {useful, not_useful, understood, not_understood}
    """
    with open(path, "r") as f:
        raw = json.load(f)

    data = {}
    for student_id_str, sessions in raw.items():
        student_id = int(student_id_str)
        data[student_id] = {}
        for session_str, rubrics in sessions.items():
            if rubrics and isinstance(rubrics, dict) and len(rubrics) > 0:
                session = int(session_str)
                data[student_id][session] = rubrics

    return data


def compute_feedback_percep_features(
    student_id: int,
    feedback_percep_data: Dict[int, Dict[int, Dict[str, Dict[str, bool]]]] = None,
) -> Tuple[List[float], List[str]]:
    """
    Compute FEEDBACK PERCEPTION feature family.

    Features from rubric-level feedback assessments:
    - Per rubric useful score: +1 (useful), -1 (not_useful), 0 (no vote) - mean across sessions (5 features)
    - Per rubric understood score: +1 (understood), -1 (not_understood), 0 (no vote) - mean (5 features)
    - Aggregate useful ratio across all rubrics and sessions (1 feature)
    - Aggregate understood ratio (1 feature)
    - Engagement: fraction of rubrics voted on (1 feature)
    - Positivity bias: useful - not_useful counts (1 feature)

    Total: 14 features
    """
    rubrics = FEEDBACK_PERCEP_RUBRICS
    short = FEEDBACK_PERCEP_RUBRIC_SHORT
    features = []
    names = []

    if feedback_percep_data is None or student_id not in feedback_percep_data:
        return [0.0] * 14, _get_feedback_percep_feature_names()

    sessions = feedback_percep_data[student_id]
    if not sessions:
        return [0.0] * 14, _get_feedback_percep_feature_names()

    # Collect scores per rubric across sessions
    useful_scores = {r: [] for r in rubrics}
    understood_scores = {r: [] for r in rubrics}

    total_useful = 0
    total_not_useful = 0
    total_understood = 0
    total_not_understood = 0
    total_votes = 0
    total_possible = 0

    for sess_num, rubric_data in sessions.items():
        for rubric in rubrics:
            if rubric not in rubric_data:
                continue

            r_data = rubric_data[rubric]
            if not isinstance(r_data, dict):
                continue

            total_possible += 1

            # Useful score
            u_score = 0
            if r_data.get("useful", False):
                u_score = 1
                total_useful += 1
                total_votes += 1
            elif r_data.get("not_useful", False):
                u_score = -1
                total_not_useful += 1
                total_votes += 1
            useful_scores[rubric].append(u_score)

            # Understood score
            und_score = 0
            if r_data.get("understood", False):
                und_score = 1
                total_understood += 1
                total_votes += 1
            elif r_data.get("not_understood", False):
                und_score = -1
                total_not_understood += 1
                total_votes += 1
            understood_scores[rubric].append(und_score)

    # Per-rubric mean useful score
    for rubric in rubrics:
        val = np.mean(useful_scores[rubric]) if useful_scores[rubric] else 0.0
        features.append(val)
        names.append(f"fbperc_useful_{short[rubric]}")

    # Per-rubric mean understood score
    for rubric in rubrics:
        val = np.mean(understood_scores[rubric]) if understood_scores[rubric] else 0.0
        features.append(val)
        names.append(f"fbperc_understood_{short[rubric]}")

    # Aggregate useful ratio
    total_useful_votes = total_useful + total_not_useful
    features.append(
        total_useful / total_useful_votes if total_useful_votes > 0 else 0.5
    )
    names.append("fbperc_useful_ratio")

    # Aggregate understood ratio
    total_understood_votes = total_understood + total_not_understood
    features.append(
        total_understood / total_understood_votes if total_understood_votes > 0 else 0.5
    )
    names.append("fbperc_understood_ratio")

    # Engagement: fraction of possible votes made
    features.append(total_votes / (total_possible * 2) if total_possible > 0 else 0.0)
    names.append("fbperc_engagement")

    # Positivity bias
    features.append((total_useful - total_not_useful) / max(total_votes, 1))
    names.append("fbperc_positivity")

    return features, names


def _get_feedback_percep_feature_names() -> List[str]:
    """Return feedback perception feature names (14 features)."""
    rubrics = FEEDBACK_PERCEP_RUBRICS
    short = FEEDBACK_PERCEP_RUBRIC_SHORT
    names = []
    for rubric in rubrics:
        names.append(f"fbperc_useful_{short[rubric]}")
    for rubric in rubrics:
        names.append(f"fbperc_understood_{short[rubric]}")
    names.extend(
        [
            "fbperc_useful_ratio",
            "fbperc_understood_ratio",
            "fbperc_engagement",
            "fbperc_positivity",
        ]
    )
    return names


# =============================================================================
# SECTION 7: FEATURE EXTRACTION - MARKOV DYNAMICS
# =============================================================================


def compute_dynamic_features(
    events: List[TimedEvent], window_sec: float
) -> Tuple[np.ndarray, List[str]]:
    """
    Compute MARKOV DYNAMICS feature family.

    Features:
    - Markov transition probabilities (25 = 5x5 matrix)
    - Sequence entropy (1 feature)
    - State distribution entropy (1 feature)

    Total: 27 features

    Note: Uses 5 states (writing + 4 revision types). Pauses are excluded
    as they overlap with other phases.
    """
    events = truncate_events_to_window(events, window_sec)

    features = []
    names = []

    state_to_idx = {s: i for i, s in enumerate(STATE_NAMES)}
    state_indices = [state_to_idx.get(e.state, 0) for e in events]

    # D1. Markov transition probabilities
    trans_matrix = np.zeros((N_STATES, N_STATES))
    for i in range(len(state_indices) - 1):
        trans_matrix[state_indices[i], state_indices[i + 1]] += 1

    row_sums = trans_matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    trans_probs = trans_matrix / row_sums

    for i, from_state in enumerate(STATE_NAMES):
        for j, to_state in enumerate(STATE_NAMES):
            features.append(trans_probs[i, j])
            names.append(f"P({to_state[:3]}|{from_state[:3]})")

    # D2. Sequence entropy (bigram entropy)
    if len(state_indices) > 1:
        bigrams = [
            (state_indices[i], state_indices[i + 1])
            for i in range(len(state_indices) - 1)
        ]
        bigram_counts = Counter(bigrams)
        total_bigrams = sum(bigram_counts.values())
        bigram_probs = np.array([c / total_bigrams for c in bigram_counts.values()])
        seq_entropy = entropy(bigram_probs, base=2)
    else:
        seq_entropy = 0.0

    features.append(seq_entropy)
    names.append("sequence_entropy")

    # D3. State distribution entropy
    state_counts = Counter(state_indices)
    total_events = sum(state_counts.values())
    if total_events > 0:
        state_probs = np.array(
            [state_counts.get(i, 0) / total_events for i in range(N_STATES)]
        )
        state_entropy = entropy(state_probs[state_probs > 0], base=2)
    else:
        state_entropy = 0.0

    features.append(state_entropy)
    names.append("state_entropy")

    return np.array(features), names


# =============================================================================
# SECTION 8: MOTIF MINING (with stability selection)
# =============================================================================


def occurs_with_gap(sequence: List[str], pattern: List[str], g_max: int) -> bool:
    """
    Check if pattern occurs in sequence with max-gap constraint.

    Gap constraint ensures "cognitive locality" - pattern symbols must be
    separated by at most g_max intervening symbols.

    Args:
        sequence: List of symbols to search in
        pattern: List of symbols to find
        g_max: Maximum number of symbols allowed BETWEEN consecutive pattern elements
               (g_max=0 means pattern symbols must be adjacent)

    Example:
        sequence = ["A", "B", "C", "D"]
        occurs_with_gap(sequence, ["A", "B"], g_max=0)  # True - adjacent
        occurs_with_gap(sequence, ["A", "C"], g_max=0)  # False - B is between them
        occurs_with_gap(sequence, ["A", "C"], g_max=1)  # True - 1 symbol (B) between
    """
    if not pattern:
        return True
    if not sequence:
        return False

    def _find_next(seq, symbol, start, max_pos):
        """Find symbol in seq[start:max_pos+1], return index or -1."""
        for i in range(start, min(max_pos + 1, len(seq))):
            if seq[i] == symbol:
                return i
        return -1

    # First symbol can be anywhere
    pos = _find_next(sequence, pattern[0], 0, len(sequence) - 1)
    if pos == -1:
        return False

    # Subsequent symbols must be within g_max positions
    for i in range(1, len(pattern)):
        # Next symbol can be at most g_max+1 positions ahead (g_max symbols between)
        max_pos = pos + g_max + 1
        pos = _find_next(sequence, pattern[i], pos + 1, max_pos)
        if pos == -1:
            return False

    return True


def count_occurrences(sequence: List[str], pattern: List[str], g_max: int) -> int:
    """Count non-overlapping occurrences of pattern in sequence."""
    if not pattern or not sequence:
        return 0

    count = 0
    start = 0

    while start < len(sequence):
        pos = start
        matched = True

        for i, sym in enumerate(pattern):
            found = False
            search_end = min(pos + g_max + 1, len(sequence)) if i > 0 else len(sequence)

            for j in range(pos, search_end):
                if sequence[j] == sym:
                    pos = j + 1
                    found = True
                    break

            if not found:
                matched = False
                break

        if matched:
            count += 1
            start = pos
        else:
            start += 1

    return count


def generate_candidates(
    alphabet: List[str], current_patterns: Set[Tuple], L_max: int
) -> Set[Tuple]:
    """Generate candidate patterns by extending existing patterns."""
    candidates = set()

    # Length 1 candidates
    for sym in alphabet:
        candidates.add((sym,))

    # Extend existing patterns
    for pattern in current_patterns:
        if len(pattern) < L_max:
            for sym in alphabet:
                candidates.add(pattern + (sym,))

    return candidates


def compute_discrimination_score(
    pattern: Tuple[str, ...],
    sequences: List[List[str]],
    labels: np.ndarray,
    g_max: int,
    min_coverage: Dict[str, int],
) -> Tuple[float, str]:
    """
    Compute discrimination score for a pattern.

    Score = |positive_coverage - negative_coverage| / total
    where positive = class with highest coverage rate
    """
    classes = np.unique(labels)
    coverage_by_class = {}

    for cls in classes:
        cls_indices = np.where(labels == cls)[0]
        cls_sequences = [sequences[i] for i in cls_indices]
        coverage = sum(
            1 for seq in cls_sequences if occurs_with_gap(seq, list(pattern), g_max)
        )
        coverage_by_class[cls] = coverage

    # Find best class
    best_class = max(coverage_by_class.keys(), key=lambda c: coverage_by_class[c])
    best_coverage = coverage_by_class[best_class]

    # Check minimum coverage
    if best_coverage < min_coverage.get(best_class, 1):
        return 0.0, best_class

    # Compute discrimination
    total = len(sequences)
    other_coverage = sum(v for k, v in coverage_by_class.items() if k != best_class)

    score = (best_coverage - other_coverage) / total if total > 0 else 0
    return max(0, score), best_class


def mine_motifs_for_fold(
    train_sequences: List[List[str]],
    train_labels: np.ndarray,
    alphabet: List[str],
    config: ExperimentConfig,
) -> List[Tuple[str, ...]]:
    """
    Mine discriminative motifs using stability selection.

    Stability selection:
    1. Bootstrap resample training data
    2. Mine top-K patterns on bootstrap sample
    3. Repeat n_bootstrap times
    4. Keep patterns selected in >= stability_threshold fraction of bootstraps
    """
    rng = np.random.RandomState(config.random_seed)
    n_train = len(train_sequences)

    pattern_counts = Counter()

    for b in range(config.n_bootstrap):
        # Bootstrap sample
        boot_indices = rng.choice(n_train, size=n_train, replace=True)
        boot_sequences = [train_sequences[i] for i in boot_indices]
        boot_labels = train_labels[boot_indices]

        # Generate and score candidates
        candidates = set()
        for L in range(1, config.L_max + 1):
            if L == 1:
                candidates = {(sym,) for sym in alphabet}
            else:
                candidates = generate_candidates(alphabet, candidates, config.L_max)

        scored = []
        for pattern in candidates:
            score, best_class = compute_discrimination_score(
                pattern,
                boot_sequences,
                boot_labels,
                config.g_max,
                config.min_pos_coverage,
            )
            if score > 0:
                scored.append((pattern, score, best_class))

        # Keep top-K
        scored.sort(key=lambda x: x[1], reverse=True)
        for pattern, score, _ in scored[: config.top_k_per_bootstrap]:
            pattern_counts[pattern] += 1

    # Apply stability threshold
    stable_patterns = [
        pattern
        for pattern, count in pattern_counts.items()
        if count / config.n_bootstrap >= config.stability_threshold
    ]

    return stable_patterns


def build_motif_features(
    sequences: List[List[str]], patterns: List[Tuple[str, ...]], g_max: int
) -> np.ndarray:
    """Build binary feature matrix: 1 if pattern occurs in sequence, 0 otherwise."""
    if not patterns:
        return np.zeros((len(sequences), 0))

    features = np.zeros((len(sequences), len(patterns)))

    for i, seq in enumerate(sequences):
        for j, pattern in enumerate(patterns):
            features[i, j] = 1 if occurs_with_gap(seq, list(pattern), g_max) else 0

    return features


# =============================================================================
# SECTION 9: MODEL TRAINING
# =============================================================================


def _get_scaler(method: str):
    """Get scaler instance based on method name."""
    if method == "standard":
        return StandardScaler()
    elif method == "minmax":
        from sklearn.preprocessing import MinMaxScaler

        return MinMaxScaler()
    elif method == "robust":
        from sklearn.preprocessing import RobustScaler

        return RobustScaler()
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def _get_feature_selector(method: str, config: ExperimentConfig, n_features: int):
    """Get feature selector instance based on method name."""
    if method == "variance":
        from sklearn.feature_selection import VarianceThreshold

        return VarianceThreshold(threshold=config.variance_threshold)
    elif method == "kbest":
        from sklearn.feature_selection import SelectKBest, mutual_info_classif

        k = min(config.k_best, n_features)  # Can't select more than available
        return SelectKBest(score_func=mutual_info_classif, k=k)
    elif method == "rfe":
        from sklearn.feature_selection import RFE

        # Use a simple logistic regression as the estimator for RFE
        estimator = LogisticRegression(
            penalty="l1",
            solver="saga",
            C=config.C,
            max_iter=500,
            random_state=config.random_seed,
        )
        n_select = min(config.rfe_n_features, n_features)
        return RFE(estimator, n_features_to_select=n_select, step=config.rfe_step)
    else:
        raise ValueError(f"Unknown feature selection method: {method}")


class PreprocessingPipeline:
    """
    Preprocessing pipeline for normalization and feature selection.

    Fits on training data only to prevent data leakage.
    """

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.scaler = None
        self.selector = None
        self.n_features_in_ = None
        self.n_features_out_ = None

    def fit_transform(self, X: np.ndarray, y: np.ndarray = None) -> np.ndarray:
        """Fit on training data and transform."""
        self.n_features_in_ = X.shape[1]
        X_processed = X.copy()

        # Step 1: Normalization
        if self.config.normalize:
            self.scaler = _get_scaler(self.config.normalize_method)
            X_processed = self.scaler.fit_transform(X_processed)

        # Step 2: Feature selection (requires labels for supervised methods)
        if self.config.feature_selection and X_processed.shape[1] > 0:
            try:
                self.selector = _get_feature_selector(
                    self.config.feature_selection, self.config, X_processed.shape[1]
                )
                X_processed = self.selector.fit_transform(X_processed, y)
            except Exception as e:
                # If feature selection fails (e.g., too few samples), skip it
                self.selector = None

        self.n_features_out_ = X_processed.shape[1]
        return X_processed

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform test data using fitted preprocessing."""
        X_processed = X.copy()

        if self.scaler is not None:
            X_processed = self.scaler.transform(X_processed)

        if self.selector is not None:
            X_processed = self.selector.transform(X_processed)

        return X_processed


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    classifier: str,
    config: ExperimentConfig,
) -> Tuple[Any, PreprocessingPipeline]:
    """
    Train classifier with preprocessing (normalization + optional feature selection).

    Returns (model, preprocessing_pipeline) tuple.
    """
    # Create and fit preprocessing pipeline
    pipeline = PreprocessingPipeline(config)
    X_processed = pipeline.fit_transform(X_train, y_train)

    # Handle edge case where all features are removed
    if X_processed.shape[1] == 0:
        return None, pipeline

    if classifier == "logreg_l1":
        model = LogisticRegression(
            penalty="l1",
            solver="saga",
            C=config.C,
            class_weight=config.class_weight,
            max_iter=config.max_iter,
            random_state=config.random_seed,
        )
    elif classifier == "logreg_l2":
        model = LogisticRegression(
            penalty="l2",
            solver="lbfgs",
            C=config.C,
            class_weight=config.class_weight,
            max_iter=config.max_iter,
            random_state=config.random_seed,
        )
    elif classifier == "ridge":
        # RidgeClassifier: L2-regularized least squares classifier
        # alpha = 1/C to match LogisticRegression convention (higher C = less regularization)
        model = RidgeClassifier(
            alpha=1.0 / config.C,
            class_weight=config.class_weight,
            random_state=config.random_seed,
        )
    elif classifier == "linear_svm":
        # LinearSVC: Linear Support Vector Classification
        # dual="auto" lets sklearn choose based on n_samples vs n_features
        model = LinearSVC(
            C=config.C,
            class_weight=config.class_weight,
            max_iter=config.max_iter,
            random_state=config.random_seed,
            dual="auto",
        )
    elif classifier == "lda":
        # Linear Discriminant Analysis
        # solver="svd" works well for small samples, doesn't require matrix inversion
        model = LinearDiscriminantAnalysis(
            solver="svd",
        )
    elif classifier == "naive_bayes":
        model = GaussianNB(var_smoothing=config.var_smoothing)
    else:
        raise ValueError(
            f"Unknown classifier: {classifier}. "
            f"Valid options: logreg_l1, logreg_l2, ridge, linear_svm, lda, naive_bayes"
        )

    model.fit(X_processed, y_train)
    return model, pipeline


def compute_multiclass_mcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Matthews Correlation Coefficient for multiclass."""
    return matthews_corrcoef(y_true, y_pred)


# =============================================================================
# SECTION 10: EVALUATION FUNCTIONS
# =============================================================================


def evaluate_families(
    students: List[Dict],
    config: ExperimentConfig,
    families: List[str],
    window_min: float,
) -> Dict:
    """
    Evaluate a specific combination of feature families using LOO-CV.

    Args:
        students: List of student data dicts with 'student_id', 'events', 'profile'
        config: Experiment configuration
        families: List of families to include, e.g., ['keystroke', 'tlx']
        window_min: Time window in minutes

    Returns:
        Dict with balanced_accuracy, macro_f1, mcc, confusion_matrix, etc.
    """
    n = len(students)
    window_sec = window_min * 60
    labels = np.array([s["profile"] for s in students])

    # Get external data sources
    tlx_data = get_tlx_data(config) if "tlx" in families else None
    feedback_eval_data = (
        get_feedback_eval_data(config) if "feedback_eval" in families else None
    )
    feedback_percep_data = (
        get_feedback_percep_data(config) if "feedback_percep" in families else None
    )

    # Precompute all feature families
    keystroke_features = []
    tlx_features = []
    markov_features = []
    feedback_eval_features = []
    feedback_percep_features = []
    symbol_sequences = []

    for s in students:
        events = s["events"]
        pause_events = s.get("pause_events", [])

        if "keystroke" in families:
            ks_feat, _ = compute_keystroke_features(
                events, window_sec, pause_events=pause_events
            )
            keystroke_features.append(ks_feat)

        if "tlx" in families:
            tlx_feat, _ = compute_tlx_features(s["student_id"], tlx_data=tlx_data)
            tlx_features.append(tlx_feat)

        if "markov" in families:
            mk_feat, _ = compute_dynamic_features(events, window_sec)
            markov_features.append(mk_feat)

        if "feedback_eval" in families:
            fb_eval_feat, _ = compute_feedback_eval_features(
                s["student_id"], feedback_eval_data=feedback_eval_data
            )
            feedback_eval_features.append(fb_eval_feat)

        if "feedback_percep" in families:
            fb_perc_feat, _ = compute_feedback_percep_features(
                s["student_id"], feedback_percep_data=feedback_percep_data
            )
            feedback_percep_features.append(fb_perc_feat)

        if "motifs" in families:
            events_truncated = truncate_events_to_window(events, window_sec)
            symbols = events_to_symbols(events_truncated, config.tempo_mode)
            symbol_sequences.append(symbols)

    X_keystroke = np.array(keystroke_features) if keystroke_features else None
    X_tlx = np.array(tlx_features) if tlx_features else None
    X_markov = np.array(markov_features) if markov_features else None
    X_feedback_eval = (
        np.array(feedback_eval_features) if feedback_eval_features else None
    )
    X_feedback_percep = (
        np.array(feedback_percep_features) if feedback_percep_features else None
    )

    family_arrays = {}
    if X_keystroke is not None:
        family_arrays["keystroke"] = X_keystroke
    if X_tlx is not None:
        family_arrays["tlx"] = X_tlx
    if X_markov is not None:
        family_arrays["markov"] = X_markov
    if X_feedback_eval is not None:
        family_arrays["feedback_eval"] = X_feedback_eval
    if X_feedback_percep is not None:
        family_arrays["feedback_percep"] = X_feedback_percep

    use_motifs = "motifs" in families
    dense_families = [f for f in families if f != "motifs"]

    def _build_dense_features(indices):
        parts = [
            family_arrays[f][indices] for f in dense_families if f in family_arrays
        ]
        if not parts:
            return np.zeros((len(indices), 0))
        return np.hstack(parts)

    def _majority(y):
        return Counter(y).most_common(1)[0][0]

    # Calculate number of dense features for importance tracking
    n_dense_features = sum(
        family_arrays[f].shape[1] for f in dense_families if f in family_arrays
    )

    classifiers = (
        [config.classifier]
        if config.classifier != "both"
        else ["logreg_l1", "naive_bayes"]
    )

    best_preds = None
    best_ba = -1.0
    best_clf = None
    best_fold_patterns = None
    best_fold_importance = None

    for clf in classifiers:
        predictions = np.empty(n, dtype=object)
        all_fold_patterns = []
        all_fold_importance = []  # Track importance from each fold

        for i in range(n):
            train_idx = np.concatenate([np.arange(0, i), np.arange(i + 1, n)])
            test_idx = np.array([i])
            train_labels = labels[train_idx]

            # Build dense features
            X_dense_train = _build_dense_features(train_idx)
            X_dense_test = _build_dense_features(test_idx)

            # Add motifs if requested
            if use_motifs:
                train_sequences = [symbol_sequences[j] for j in train_idx]
                alphabet = sorted(set(sym for seq in train_sequences for sym in seq))
                patterns = mine_motifs_for_fold(
                    train_sequences, train_labels, alphabet, config
                )
                all_fold_patterns.append(patterns)

                if patterns:
                    X_motif_train = build_motif_features(
                        train_sequences, patterns, config.g_max
                    )
                    X_motif_test = build_motif_features(
                        [symbol_sequences[i]], patterns, config.g_max
                    )
                else:
                    X_motif_train = np.zeros((len(train_idx), 0))
                    X_motif_test = np.zeros((1, 0))

                if X_dense_train.shape[1] > 0:
                    X_train = np.hstack([X_dense_train, X_motif_train])
                    X_test = np.hstack([X_dense_test, X_motif_test])
                else:
                    X_train = X_motif_train
                    X_test = X_motif_test
            else:
                all_fold_patterns.append(None)
                X_train = X_dense_train
                X_test = X_dense_test

            if X_train.shape[1] == 0:
                predictions[i] = _majority(train_labels)
                all_fold_importance.append(None)
                continue

            try:
                model, pipeline = train_model(
                    X_train, train_labels, classifier=clf, config=config
                )
                if model is None:
                    predictions[i] = _majority(train_labels)
                    all_fold_importance.append(None)
                else:
                    predictions[i] = model.predict(pipeline.transform(X_test))[0]

                    # Collect coefficients for feature importance
                    if hasattr(model, "coef_"):
                        fold_importance = np.mean(np.abs(model.coef_), axis=0)
                        # Handle feature selection: expand to full feature space
                        if pipeline.selector is not None:
                            selected_mask = pipeline.selector.get_support()
                            full_fold_importance = np.zeros(n_dense_features)
                            full_fold_importance[selected_mask] = fold_importance
                            fold_importance = full_fold_importance
                        all_fold_importance.append(fold_importance)
                    else:
                        all_fold_importance.append(None)
            except Exception:
                predictions[i] = _majority(train_labels)
                all_fold_importance.append(None)

        ba = balanced_accuracy_score(labels, predictions)
        if ba > best_ba:
            best_ba = ba
            best_preds = predictions
            best_clf = clf
            best_fold_patterns = all_fold_patterns if use_motifs else None
            best_fold_importance = all_fold_importance.copy()

    conf_mat = confusion_matrix(labels, best_preds, labels=["FV", "BC", "IA"])

    # Compute stable patterns (patterns that appeared in multiple folds)
    stable_patterns = []
    if best_fold_patterns:
        pattern_counts = Counter()
        for fold_patterns in best_fold_patterns:
            if fold_patterns:
                for p in fold_patterns:
                    pattern_counts[tuple(p)] += 1
        # Sort by frequency (most stable first)
        stable_patterns = [(list(p), c) for p, c in pattern_counts.most_common()]

    # Compute feature importance from LOO fold coefficients
    # This shows which features the actual predictive models found useful
    # Works for all linear classifiers with coef_ attribute
    feature_importance = None
    feature_names = None
    fold_nonzero_counts = None

    # Classifiers that have interpretable coefficients
    coef_classifiers = {"logreg_l1", "logreg_l2", "ridge", "linear_svm", "lda"}

    if best_clf in coef_classifiers and best_fold_importance:
        try:
            # Get feature names for dense features
            dense_names = []
            for fam in dense_families:
                if fam == "keystroke":
                    dense_names.extend(_get_keystroke_feature_names())
                elif fam == "tlx":
                    dense_names.extend(_get_tlx_feature_names())
                elif fam == "markov":
                    for from_s in STATE_NAMES:
                        for to_s in STATE_NAMES:
                            dense_names.append(f"P({to_s[:3]}|{from_s[:3]})")
                    dense_names.extend(["sequence_entropy", "state_entropy"])
                elif fam == "feedback_eval":
                    dense_names.extend(_get_feedback_eval_feature_names())
                elif fam == "feedback_percep":
                    dense_names.extend(_get_feedback_percep_feature_names())

            # Add motif names if used
            if use_motifs and stable_patterns:
                for p, _ in stable_patterns[: config.n_bootstrap]:
                    dense_names.append("motif:" + "â†’".join(p))

            feature_names = dense_names

            # Aggregate importance across folds
            valid_importance = [imp for imp in best_fold_importance if imp is not None]
            if valid_importance:
                # Stack and compute mean importance across folds
                importance_matrix = np.vstack(valid_importance)
                feature_importance = np.mean(importance_matrix, axis=0)

                # Also count how many folds each feature was non-zero
                fold_nonzero_counts = np.sum(importance_matrix > 0, axis=0)
        except Exception:
            pass  # Feature importance extraction is optional

    return {
        "balanced_accuracy": best_ba,
        "macro_f1": f1_score(labels, best_preds, average="macro"),
        "mcc": compute_multiclass_mcc(labels, best_preds),
        "confusion_matrix": conf_mat,
        "predictions": best_preds,
        "fold_patterns": best_fold_patterns,
        "stable_patterns": stable_patterns,
        "feature_importance": feature_importance,
        "feature_names": feature_names,
        "fold_nonzero_counts": fold_nonzero_counts,
        "n_folds": n,
        "best_classifier": best_clf,
    }


def evaluate_stacked(
    students: List[Dict],
    config: ExperimentConfig,
    base_a_families: List[str],
    base_b_families: List[str],
    window_min: float,
) -> Dict:
    """
    Evaluate stacked (late fusion) model with specified base learner configurations.

    Args:
        students: List of student data dicts
        config: Experiment configuration
        base_a_families: Families for base learner A (e.g., ['keystroke', 'tlx', 'markov'])
        base_b_families: Families for base learner B (e.g., ['motifs'])
        window_min: Time window in minutes

    Returns:
        Dict with balanced_accuracy, macro_f1, mcc, confusion_matrix, etc.
    """
    n = len(students)
    window_sec = window_min * 60
    labels = np.array([s["profile"] for s in students])

    # Get external data sources
    all_families = set(base_a_families + base_b_families)
    tlx_data = get_tlx_data(config) if "tlx" in all_families else None
    feedback_eval_data = (
        get_feedback_eval_data(config) if "feedback_eval" in all_families else None
    )
    feedback_percep_data = (
        get_feedback_percep_data(config) if "feedback_percep" in all_families else None
    )

    # Precompute all feature families
    keystroke_features = []
    tlx_features = []
    markov_features = []
    feedback_eval_features = []
    feedback_percep_features = []
    symbol_sequences = []

    for s in students:
        events = s["events"]
        pause_events = s.get("pause_events", [])

        ks_feat, _ = compute_keystroke_features(
            events, window_sec, pause_events=pause_events
        )
        keystroke_features.append(ks_feat)

        tlx_feat, _ = compute_tlx_features(s["student_id"], tlx_data=tlx_data)
        tlx_features.append(tlx_feat)

        mk_feat, _ = compute_dynamic_features(events, window_sec)
        markov_features.append(mk_feat)

        fb_eval_feat, _ = compute_feedback_eval_features(
            s["student_id"], feedback_eval_data=feedback_eval_data
        )
        feedback_eval_features.append(fb_eval_feat)

        fb_perc_feat, _ = compute_feedback_percep_features(
            s["student_id"], feedback_percep_data=feedback_percep_data
        )
        feedback_percep_features.append(fb_perc_feat)

        events_truncated = truncate_events_to_window(events, window_sec)
        symbols = events_to_symbols(events_truncated, config.tempo_mode)
        symbol_sequences.append(symbols)

    X_keystroke = np.array(keystroke_features)
    X_tlx = np.array(tlx_features)
    X_markov = np.array(markov_features)
    X_feedback_eval = np.array(feedback_eval_features)
    X_feedback_percep = np.array(feedback_percep_features)

    family_arrays = {
        "keystroke": X_keystroke,
        "tlx": X_tlx,
        "markov": X_markov,
        "feedback_eval": X_feedback_eval,
        "feedback_percep": X_feedback_percep,
    }

    dense_a = [f for f in base_a_families if f != "motifs"]
    use_motifs_a = "motifs" in base_a_families
    dense_b = [f for f in base_b_families if f != "motifs"]
    use_motifs_b = "motifs" in base_b_families

    class_order = ["FV", "BC", "IA"]

    def _majority(y):
        return Counter(y).most_common(1)[0][0]

    def _build_features(
        indices, dense_list, use_motifs, train_labels=None, train_idx=None
    ):
        """Build feature matrix from specified families."""
        parts = [family_arrays[f][indices] for f in dense_list if f in family_arrays]
        X_dense = np.hstack(parts) if parts else np.zeros((len(indices), 0))

        if not use_motifs:
            return X_dense, []

        if train_labels is not None:
            train_sequences = [symbol_sequences[j] for j in train_idx]
            alphabet = sorted(set(sym for seq in train_sequences for sym in seq))
            patterns = mine_motifs_for_fold(
                train_sequences, train_labels, alphabet, config
            )

            if patterns:
                X_motif = build_motif_features(
                    [symbol_sequences[j] for j in indices], patterns, config.g_max
                )
            else:
                X_motif = np.zeros((len(indices), 0))
        else:
            X_motif = np.zeros((len(indices), 0))
            patterns = []

        if X_dense.shape[1] > 0 and X_motif.shape[1] > 0:
            return np.hstack([X_dense, X_motif]), patterns
        elif X_motif.shape[1] > 0:
            return X_motif, patterns
        else:
            return X_dense, patterns

    def _proba_aligned(model, pipeline, X):
        """Get class probabilities aligned with class_order."""
        if model is None:
            # Return uniform probabilities if model failed
            return np.ones(len(class_order)) / len(class_order)

        proba = np.zeros(len(class_order), dtype=float)
        X_transformed = pipeline.transform(X)

        if hasattr(model, "predict_proba"):
            raw = model.predict_proba(X_transformed)[0]
            for cls, p in zip(model.classes_, raw):
                if cls in class_order:
                    proba[class_order.index(cls)] = p
        else:
            pred = model.predict(X_transformed)[0]
            proba[class_order.index(pred)] = 1.0
        return proba

    base_classifier = config.classifier if config.classifier != "both" else "logreg_l1"
    predictions = np.empty(n, dtype=object)
    all_fold_patterns = []

    for i in range(n):
        train_idx = np.concatenate([np.arange(0, i), np.arange(i + 1, n)])
        y_train = labels[train_idx]

        # Train base A
        X_a_train, patterns_a = _build_features(
            train_idx, dense_a, use_motifs_a, y_train, train_idx
        )
        X_a_test, _ = _build_features(np.array([i]), dense_a, use_motifs_a)

        if X_a_train.shape[1] > 0:
            try:
                model_a, pipeline_a = train_model(
                    X_a_train, y_train, classifier=base_classifier, config=config
                )
                proba_a = _proba_aligned(model_a, pipeline_a, X_a_test)
            except Exception:
                proba_a = np.zeros(len(class_order))
                proba_a[class_order.index(_majority(y_train))] = 1.0
        else:
            proba_a = np.zeros(len(class_order))
            proba_a[class_order.index(_majority(y_train))] = 1.0

        # Train base B
        X_b_train, patterns_b = _build_features(
            train_idx, dense_b, use_motifs_b, y_train, train_idx
        )
        X_b_test, _ = _build_features(np.array([i]), dense_b, use_motifs_b)
        all_fold_patterns.append(
            patterns_a + patterns_b if patterns_a or patterns_b else []
        )

        if X_b_train.shape[1] > 0:
            try:
                model_b, pipeline_b = train_model(
                    X_b_train, y_train, classifier=base_classifier, config=config
                )
                proba_b = _proba_aligned(model_b, pipeline_b, X_b_test)
            except Exception:
                proba_b = np.zeros(len(class_order))
                proba_b[class_order.index(_majority(y_train))] = 1.0
        else:
            proba_b = np.zeros(len(class_order))
            proba_b[class_order.index(_majority(y_train))] = 1.0

        # Combine predictions
        avg_proba = 0.5 * proba_a + 0.5 * proba_b
        predictions[i] = class_order[np.argmax(avg_proba)]

    conf_mat = confusion_matrix(labels, predictions, labels=["FV", "BC", "IA"])

    return {
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
        "mcc": compute_multiclass_mcc(labels, predictions),
        "confusion_matrix": conf_mat,
        "predictions": predictions,
        "fold_patterns": all_fold_patterns,
        "stacking_method": config.stacking_method,
    }


# =============================================================================
# SECTION 11: MAIN EXPERIMENT RUNNER
# =============================================================================


def _load_from_pickle(data_path: Path, config: ExperimentConfig) -> List[Dict]:
    """Load student data from pickle file (legacy format)."""
    with open(data_path, "rb") as f:
        texts = pickle.load(f)

    students = []
    for text in texts:
        events = extract_timed_events(text)
        pause_events = extract_pause_events(text)
        profile = assign_profile(
            text,
            fv_first_check_ratio=config.fv_first_check_ratio,
            fv_max_checks=config.fv_max_checks,
            bc_min_checks=config.bc_min_checks,
            bc_max_interval_sec=config.bc_max_interval_sec,
        )
        if profile in ["FV", "BC", "IA"]:
            students.append(
                {
                    "student_id": int(text.student_id),
                    "events": events,
                    "pause_events": pause_events,
                    "profile": profile,
                }
            )
    return students


def _load_from_parquet(data_path: Path, config: ExperimentConfig) -> List[Dict]:
    """
    Load student data from parquet file.

    Expects events.parquet with columns: student_id, text_id, event_type, event_subtype,
    start_time, duration. Also looks for texts_metadata.parquet in same directory
    for AI timestamps and total_time.

    IMPORTANT: Iterates over texts (sessions), not students. Each student may have
    multiple sessions, but only the one with AI usage (FV/BC/IA profile) is kept.
    """
    import pandas as pd

    events_df = pd.read_parquet(data_path)

    # Try to find metadata file in same directory
    metadata_path = data_path.parent / "texts_metadata.parquet"
    if metadata_path.exists():
        metadata_df = pd.read_parquet(metadata_path)
    else:
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}. "
            "Required for profile assignment (contains AI timestamps)."
        )

    students = []

    # Iterate over TEXTS (sessions), not students
    # Each row in metadata is one text/session for one student
    for _, text_meta in metadata_df.iterrows():
        student_id = int(text_meta["student_id"])
        text_id = text_meta["text_id"]

        # Get events for THIS SPECIFIC TEXT (student_id + text_id)
        text_events = events_df[
            (events_df["student_id"] == student_id) & (events_df["text_id"] == text_id)
        ]

        # Valid revision types (must match STATE_TO_SYMBOL)
        valid_rev_types = {"Surface", "Lexical", "Organisational", "Meaning-oriented"}

        # Convert to TimedEvent objects - separate activity and pause events
        events = []  # Activity events (writing + revisions)
        pause_events = []  # Pause events (separate layer)

        for _, row in text_events.iterrows():
            if row["event_type"] == "pause":
                # Pause events go to separate list
                pause_events.append(
                    TimedEvent(
                        time=row["start_time"],
                        duration=row["duration"],
                        state="pause",
                    )
                )
            elif row["event_type"] == "revision":
                rev_type = (
                    row["event_subtype"]
                    if pd.notna(row["event_subtype"])
                    else "Surface"
                )
                # Default to Surface if type is not recognized (matches extract_timed_events)
                state = rev_type if rev_type in valid_rev_types else "Surface"
                events.append(
                    TimedEvent(
                        time=row["start_time"],
                        duration=row["duration"],
                        state=state,
                    )
                )
            else:
                # Writing events
                events.append(
                    TimedEvent(
                        time=row["start_time"],
                        duration=row["duration"],
                        state="writing",
                    )
                )

        # Sort by time
        events.sort(key=lambda e: e.time)
        pause_events.sort(key=lambda e: e.time)

        # Parse AI timestamps and compute profile
        ai_timestamps_str = text_meta.get("ai_timestamps_ms", "[]")
        if pd.isna(ai_timestamps_str) or ai_timestamps_str == "":
            ai_timestamps = []
        else:
            # IMPORTANT: Must sort timestamps to match assign_profile() behavior
            ai_timestamps = sorted(json.loads(ai_timestamps_str))

        # Match assign_profile: use 1 if total_time is falsy
        total_time = text_meta.get("total_time", 0) or 1
        num_checks = len(ai_timestamps)

        # Profile assignment (same logic as assign_profile function)
        if num_checks == 0:
            profile = "Non-User"
        else:
            first_check_ratio = (
                (ai_timestamps[0] / 1000) / total_time if total_time > 0 else 0
            )
            avg_interval = 9999  # Match v8 behavior
            if num_checks > 1:
                intervals = np.diff([t / 1000 for t in ai_timestamps])
                avg_interval = np.mean(intervals)

            # Use same conditions as assign_profile function
            if (
                first_check_ratio > config.fv_first_check_ratio
                and num_checks <= config.fv_max_checks
            ):
                profile = "FV"
            elif (
                num_checks >= config.bc_min_checks
                and avg_interval < config.bc_max_interval_sec
            ):
                profile = "BC"
            else:
                profile = "IA"

        # Only keep AI users (FV, BC, IA)
        if profile in ["FV", "BC", "IA"]:
            students.append(
                {
                    "student_id": student_id,
                    "events": events,
                    "pause_events": pause_events,
                    "profile": profile,
                }
            )

    return students


def run_experiment(data_path: str, config: ExperimentConfig = None) -> Dict:
    """
    Run experiments according to config.experiment_plan.

    The experiment_plan specifies:
    - 'individual': List of families to test alone
    - 'combined': List of family combinations (early fusion)
    - 'stacked': List of (base_a, base_b) configs (late fusion)

    Args:
        data_path: Path to data file (supports .parquet or .pkl)
        config: Experiment configuration

    Returns:
        Dict with:
        - 'windows': List of time windows
        - 'experiments': Dict mapping experiment name -> list of results per window
        - 'config': Configuration used
        - 'significance': Optional significance test results (if run_permutation_test=True)
    """
    if config is None:
        config = ExperimentConfig()

    # Load data based on file extension
    data_path = Path(data_path)

    if data_path.suffix == ".parquet":
        students = _load_from_parquet(data_path, config)
    elif data_path.suffix == ".pkl":
        students = _load_from_pickle(data_path, config)
    else:
        raise ValueError(
            f"Unsupported file format: {data_path.suffix}. Use .parquet or .pkl"
        )

    labels = np.array([s["profile"] for s in students])
    plan = config.experiment_plan

    if config.verbose:
        print("=" * 80)
        print("EXPERIMENT")
        print("=" * 80)
        print(f"\nDataset: N = {len(students)}")
        print(f"Class distribution: {Counter(labels)}")
        print(f"\nExperiment Plan:")
        if plan.get("individual"):
            print(f"  Individual: {plan['individual']}")
        if plan.get("combined"):
            print(f"  Combined: {['+'.join(c) for c in plan['combined']]}")
        if plan.get("stacked"):
            print(
                f"  Stacked: {[ '+'.join(a) + '|' + '+'.join(b) for a, b in plan['stacked']]}"
            )
        print(f"\nConfiguration:")
        print(f"  Time windows: {config.time_windows_min} min")
        print(f"  Classifier: {config.classifier}, C={config.C}")
        if config.n_jobs != 1:
            print(f"  Parallelization: n_jobs={config.n_jobs}")

    # Build list of experiments
    experiments = []

    for fam in plan.get("individual", []):
        experiments.append((fam, "individual", [fam]))

    for combo in plan.get("combined", []):
        name = "+".join(combo)
        experiments.append((name, "combined", combo))

    for base_a, base_b in plan.get("stacked", []):
        name = f"{'+'.join(base_a)}|{'+'.join(base_b)}"
        experiments.append((name, "stacked", (base_a, base_b)))

    # Results storage
    results = {
        "windows": config.time_windows_min,
        "experiments": {name: [] for name, _, _ in experiments},
        "config": {
            "experiment_plan": plan,
            "classifier": config.classifier,
            "C": config.C,
            "n_jobs": config.n_jobs,
        },
    }

    # Build all jobs
    jobs = [
        (window, exp_name, exp_type, exp_cfg)
        for window in config.time_windows_min
        for exp_name, exp_type, exp_cfg in experiments
    ]

    def _run_single_job(window, exp_name, exp_type, exp_cfg, students, config):
        if exp_type in ("individual", "combined"):
            return (
                window,
                exp_name,
                evaluate_families(students, config, exp_cfg, window),
            )
        else:
            base_a, base_b = exp_cfg
            return (
                window,
                exp_name,
                evaluate_stacked(students, config, base_a, base_b, window),
            )

    if config.n_jobs == 1:
        # Sequential
        for window in config.time_windows_min:
            if config.verbose:
                print(f"\n{'-' * 60}")
                print(f"Window: {window} min")
                print("-" * 60)

            for exp_name, exp_type, exp_cfg in experiments:
                if exp_type in ("individual", "combined"):
                    res = evaluate_families(students, config, exp_cfg, window)
                else:
                    base_a, base_b = exp_cfg
                    res = evaluate_stacked(students, config, base_a, base_b, window)

                results["experiments"][exp_name].append(res)

                if config.verbose:
                    print(
                        f"  {exp_name:30s}: BA={res['balanced_accuracy']:.3f}, "
                        f"F1={res['macro_f1']:.3f}, MCC={res['mcc']:+.3f}"
                    )
    else:
        # Parallel
        if config.verbose:
            print(f"\nRunning {len(jobs)} jobs in parallel...")

        parallel_results = Parallel(
            n_jobs=config.n_jobs, verbose=10 if config.verbose else 0
        )(
            delayed(_run_single_job)(
                window, exp_name, exp_type, exp_cfg, students, config
            )
            for window, exp_name, exp_type, exp_cfg in jobs
        )

        # Organize results
        results_by_key = {}
        for window, exp_name, res in parallel_results:
            results_by_key[(exp_name, window)] = res

        for exp_name, _, _ in experiments:
            for window in config.time_windows_min:
                results["experiments"][exp_name].append(
                    results_by_key[(exp_name, window)]
                )

        if config.verbose:
            print("\n" + "-" * 60)
            print("Results Summary:")
            print("-" * 60)
            for window in config.time_windows_min:
                print(f"\nWindow: {window} min")
                for exp_name, _, _ in experiments:
                    idx = config.time_windows_min.index(window)
                    res = results["experiments"][exp_name][idx]
                    print(
                        f"  {exp_name:30s}: BA={res['balanced_accuracy']:.3f}, "
                        f"F1={res['macro_f1']:.3f}, MCC={res['mcc']:+.3f}"
                    )

    # Run significance tests if requested
    if config.run_permutation_test:
        if config.verbose:
            print("\n" + "=" * 80)
            print("STATISTICAL SIGNIFICANCE TESTING")
            print("=" * 80)

        results["significance"] = run_significance_tests(
            students, results, config, n_permutations=config.n_permutations
        )

    # Save results if output_path specified
    if config.output_path:
        save_results(results, config.output_path)
        if config.verbose:
            print(f"\nResults saved to: {config.output_path}")

    return results


# =============================================================================
# SECTION 12: SIGNIFICANCE TESTING
# =============================================================================


def permutation_test(
    students: List[Dict],
    config: ExperimentConfig,
    families: List[str],
    window_min: float,
    observed_ba: float,
    n_permutations: int = 500,
    verbose: bool = False,
) -> Dict:
    """
    Permutation test to assess statistical significance.

    NULL HYPOTHESIS: No relationship between features and labels.

    Returns:
        Dict with p_value, null_distribution, interpretation
    """
    labels = np.array([s["profile"] for s in students])

    def _single_permutation(perm_idx):
        rng = np.random.RandomState(config.random_seed + perm_idx)
        shuffled_labels = rng.permutation(labels)

        students_shuffled = [
            {
                "student_id": s["student_id"],
                "events": s["events"],
                "profile": shuffled_labels[i],
            }
            for i, s in enumerate(students)
        ]

        result = evaluate_families(students_shuffled, config, families, window_min)
        return result["balanced_accuracy"]

    if config.n_jobs == 1:
        null_scores = []
        for perm_idx in range(n_permutations):
            if verbose and (perm_idx + 1) % 100 == 0:
                print(f"    Permutation {perm_idx + 1}/{n_permutations}...")
            null_scores.append(_single_permutation(perm_idx))
    else:
        if verbose:
            print(f"    Running {n_permutations} permutations in parallel...")
        null_scores = Parallel(n_jobs=config.n_jobs, verbose=5 if verbose else 0)(
            delayed(_single_permutation)(perm_idx) for perm_idx in range(n_permutations)
        )

    null_scores = np.array(null_scores)
    p_value = np.mean(null_scores >= observed_ba)

    if p_value < 0.01:
        interpretation = f"Highly significant (p={p_value:.4f})"
    elif p_value < 0.05:
        interpretation = f"Significant (p={p_value:.4f})"
    elif p_value < 0.10:
        interpretation = f"Marginally significant (p={p_value:.4f})"
    else:
        interpretation = f"Not significant (p={p_value:.4f})"

    return {
        "p_value": p_value,
        "null_distribution": null_scores,
        "null_mean": np.mean(null_scores),
        "null_std": np.std(null_scores),
        "observed": observed_ba,
        "interpretation": interpretation,
        "n_permutations": n_permutations,
    }


def run_significance_tests(
    students: List[Dict],
    results: Dict,
    config: ExperimentConfig,
    n_permutations: int = 500,
) -> Dict:
    """
    Run permutation tests for best-performing configuration per experiment.

    Tests only the best window for each experiment to save computation.
    """
    sig_results = {}
    experiments = results["experiments"]
    windows = results["windows"]

    for exp_name, exp_results in experiments.items():
        # Find best window
        best_idx = np.argmax([r["balanced_accuracy"] for r in exp_results])
        best_window = windows[best_idx]
        best_ba = exp_results[best_idx]["balanced_accuracy"]
        best_mcc = exp_results[best_idx].get("mcc", 0)

        # Skip if MCC <= 0 (below chance, no point testing significance)
        if config.skip_permutation_if_mcc_nonpositive and best_mcc <= 0:
            if config.verbose:
                print(f"\n  Skipping {exp_name} @ {best_window}min (MCC={best_mcc:.3f} <= 0)")
            sig_results[exp_name] = {
                best_window: {
                    "skipped": True,
                    "reason": "MCC <= 0",
                    "observed_ba": best_ba,
                    "observed_mcc": best_mcc,
                }
            }
            continue

        # Determine families from experiment name
        if "|" in exp_name:
            # Stacked: skip for now (would need separate handling)
            continue
        elif "+" in exp_name:
            families = exp_name.split("+")
        else:
            families = [exp_name]

        if config.verbose:
            print(f"\n  Testing {exp_name} @ {best_window}min (BA={best_ba:.3f}, MCC={best_mcc:.3f})...")

        perm_result = permutation_test(
            students,
            config,
            families,
            best_window,
            best_ba,
            n_permutations,
            verbose=config.verbose,
        )

        sig_results[exp_name] = {best_window: perm_result}

        if config.verbose:
            print(f"    -> {perm_result['interpretation']}")

    return sig_results



# =============================================================================
# SECTION 13: SENSITIVITY ANALYSIS
# =============================================================================


def run_sensitivity_analysis(
    students: List[Dict],
    config: ExperimentConfig,
    sens_config: SensitivityConfig = None,
    verbose: bool = True,
) -> Dict:
    """
    Run one-at-a-time parameter sensitivity analysis.

    Tests how performance varies when each parameter is changed while
    holding others at baseline values.

    Args:
        students: List of student data
        config: Base experiment configuration
        sens_config: Sensitivity analysis configuration
        verbose: Print progress

    Returns:
        Dictionary with sensitivity results for each parameter
    """
    if sens_config is None:
        sens_config = SensitivityConfig()

    window_min = sens_config.test_window_min
    families = sens_config.test_families

    if verbose:
        print("\n" + "=" * 80)
        print("PARAMETER SENSITIVITY ANALYSIS")
        print("=" * 80)
        print(f"\nMethodology: One-at-a-time (OAT) analysis")
        print(f"Test window: {window_min} minutes")
        print(f"Test families: {families}")
        print(
            f"Baseline: L_max={sens_config.baseline_L_max}, "
            f"g_max={sens_config.baseline_g_max}, "
            f"stability={sens_config.baseline_stability_threshold}, "
            f"C={sens_config.baseline_C}"
        )

    results = {
        "window": window_min,
        "families": families,
        "baseline": {
            "L_max": sens_config.baseline_L_max,
            "g_max": sens_config.baseline_g_max,
            "stability_threshold": sens_config.baseline_stability_threshold,
            "C": sens_config.baseline_C,
        },
        "parameters": {},
    }

    # Test L_max sensitivity
    if verbose:
        print(f"\n{'-' * 60}")
        print("Testing sensitivity to L_max (motif length)")
        print("-" * 60)

    L_max_results = []
    for L_max in sens_config.L_max_values:
        test_config = ExperimentConfig(
            L_max=L_max,
            g_max=sens_config.baseline_g_max,
            stability_threshold=sens_config.baseline_stability_threshold,
            C=sens_config.baseline_C,
            n_bootstrap=sens_config.baseline_n_bootstrap,
            tlx_data=config.tlx_data,
            tlx_data_path=config.tlx_data_path,
            verbose=False,
        )

        result = evaluate_families(students, test_config, families, window_min)
        L_max_results.append(
            {
                "value": L_max,
                "balanced_accuracy": result["balanced_accuracy"],
                "macro_f1": result["macro_f1"],
            }
        )

        if verbose:
            print(
                f"  L_max={L_max}: BA={result['balanced_accuracy']:.3f}, F1={result['macro_f1']:.3f}"
            )

    results["parameters"]["L_max"] = {
        "values": sens_config.L_max_values,
        "results": L_max_results,
        "description": "Maximum motif length",
    }

    # Test g_max sensitivity
    if verbose:
        print(f"\n{'-' * 60}")
        print("Testing sensitivity to g_max (gap constraint)")
        print("-" * 60)

    g_max_results = []
    for g_max in sens_config.g_max_values:
        test_config = ExperimentConfig(
            L_max=sens_config.baseline_L_max,
            g_max=g_max,
            stability_threshold=sens_config.baseline_stability_threshold,
            C=sens_config.baseline_C,
            n_bootstrap=sens_config.baseline_n_bootstrap,
            tlx_data=config.tlx_data,
            tlx_data_path=config.tlx_data_path,
            verbose=False,
        )

        result = evaluate_families(students, test_config, families, window_min)
        g_max_results.append(
            {
                "value": g_max,
                "balanced_accuracy": result["balanced_accuracy"],
                "macro_f1": result["macro_f1"],
            }
        )

        if verbose:
            print(
                f"  g_max={g_max}: BA={result['balanced_accuracy']:.3f}, F1={result['macro_f1']:.3f}"
            )

    results["parameters"]["g_max"] = {
        "values": sens_config.g_max_values,
        "results": g_max_results,
        "description": "Maximum gap between motif symbols",
    }

    # Test stability_threshold sensitivity
    if verbose:
        print(f"\n{'-' * 60}")
        print("Testing sensitivity to stability_threshold")
        print("-" * 60)

    threshold_results = []
    for threshold in sens_config.stability_threshold_values:
        test_config = ExperimentConfig(
            L_max=sens_config.baseline_L_max,
            g_max=sens_config.baseline_g_max,
            stability_threshold=threshold,
            C=sens_config.baseline_C,
            n_bootstrap=sens_config.baseline_n_bootstrap,
            tlx_data=config.tlx_data,
            tlx_data_path=config.tlx_data_path,
            verbose=False,
        )

        result = evaluate_families(students, test_config, families, window_min)
        threshold_results.append(
            {
                "value": threshold,
                "balanced_accuracy": result["balanced_accuracy"],
                "macro_f1": result["macro_f1"],
            }
        )

        if verbose:
            print(
                f"  threshold={threshold}: BA={result['balanced_accuracy']:.3f}, F1={result['macro_f1']:.3f}"
            )

    results["parameters"]["stability_threshold"] = {
        "values": sens_config.stability_threshold_values,
        "results": threshold_results,
        "description": "Minimum bootstrap selection frequency",
    }

    # Test C sensitivity
    if verbose:
        print(f"\n{'-' * 60}")
        print("Testing sensitivity to C (regularization)")
        print("-" * 60)

    C_results = []
    for C in sens_config.C_values:
        test_config = ExperimentConfig(
            L_max=sens_config.baseline_L_max,
            g_max=sens_config.baseline_g_max,
            stability_threshold=sens_config.baseline_stability_threshold,
            C=C,
            n_bootstrap=sens_config.baseline_n_bootstrap,
            tlx_data=config.tlx_data,
            tlx_data_path=config.tlx_data_path,
            verbose=False,
        )

        result = evaluate_families(students, test_config, families, window_min)
        C_results.append(
            {
                "value": C,
                "balanced_accuracy": result["balanced_accuracy"],
                "macro_f1": result["macro_f1"],
            }
        )

        if verbose:
            print(
                f"  C={C}: BA={result['balanced_accuracy']:.3f}, F1={result['macro_f1']:.3f}"
            )

    results["parameters"]["C"] = {
        "values": sens_config.C_values,
        "results": C_results,
        "description": "Regularization strength (smaller = more regularization)",
    }

    # Compute summary
    results["summary"] = _compute_sensitivity_summary(results)

    if verbose:
        print(f"\n{'-' * 60}")
        print("SENSITIVITY SUMMARY")
        print("-" * 60)
        for param, summary in results["summary"].items():
            print(f"\n  {param}:")
            print(
                f"    BA range: [{summary['ba_min']:.3f}, {summary['ba_max']:.3f}] (Δ = {summary['ba_range']:.3f})"
            )
            stability = "STABLE" if summary["is_stable"] else "SENSITIVE"
            print(
                f"    Stability: {stability} (range {'<' if summary['is_stable'] else '>'} 0.05)"
            )

    return results


def _compute_sensitivity_summary(results: Dict) -> Dict:
    """Compute summary statistics for sensitivity analysis."""
    summary = {}

    for param, data in results["parameters"].items():
        bas = [r["balanced_accuracy"] for r in data["results"]]
        f1s = [r["macro_f1"] for r in data["results"]]
        values = data["values"]

        ba_min, ba_max = min(bas), max(bas)
        ba_range = ba_max - ba_min

        best_idx = np.argmax(bas)
        worst_idx = np.argmin(bas)

        summary[param] = {
            "ba_min": ba_min,
            "ba_max": ba_max,
            "ba_range": ba_range,
            "ba_mean": np.mean(bas),
            "ba_std": np.std(bas),
            "f1_mean": np.mean(f1s),
            "f1_std": np.std(f1s),
            "best_value": values[best_idx],
            "worst_value": values[worst_idx],
            "is_stable": ba_range < 0.05,
        }

    return summary


def plot_sensitivity(results: Dict, output_path: str = None):
    """
    Generate sensitivity analysis plots.

    Creates a 2x2 grid showing how BA changes with each parameter.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    param_order = ["L_max", "g_max", "stability_threshold", "C"]
    param_labels = {
        "L_max": "Maximum Motif Length (L_max)",
        "g_max": "Gap Constraint (g_max)",
        "stability_threshold": "Stability Threshold",
        "C": "Regularization (C)",
    }

    baseline = results["baseline"]

    for idx, param in enumerate(param_order):
        ax = axes[idx]
        data = results["parameters"][param]

        values = data["values"]
        bas = [r["balanced_accuracy"] for r in data["results"]]
        f1s = [r["macro_f1"] for r in data["results"]]

        ax.plot(
            range(len(values)),
            bas,
            "o-",
            color="#2E86AB",
            linewidth=2,
            markersize=8,
            label="Balanced Accuracy",
        )
        ax.plot(
            range(len(values)),
            f1s,
            "s--",
            color="#A23B72",
            linewidth=2,
            markersize=6,
            label="Macro F1",
            alpha=0.7,
        )

        # Mark baseline
        if param in baseline:
            baseline_val = baseline[param]
            if baseline_val in values:
                baseline_idx = values.index(baseline_val)
                ax.axvline(
                    x=baseline_idx,
                    color="gray",
                    linestyle=":",
                    alpha=0.7,
                    label="Baseline",
                )

        ax.axhline(y=0.333, color="red", linestyle="--", alpha=0.5, label="Chance")

        ax.set_xticks(range(len(values)))
        ax.set_xticklabels([str(v) for v in values])
        ax.set_xlabel(param_labels.get(param, param), fontsize=10)
        ax.set_ylabel("Score", fontsize=10)
        ax.set_ylim(0.2, 0.8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)

        # Add stability indicator
        summary = results["summary"][param]
        stability_text = "STABLE" if summary["is_stable"] else "SENSITIVE"
        stability_color = "green" if summary["is_stable"] else "orange"
        ax.text(
            0.02,
            0.98,
            f"Δ={summary['ba_range']:.3f} ({stability_text})",
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="top",
            color=stability_color,
            fontweight="bold",
        )

    plt.suptitle(
        f'Parameter Sensitivity Analysis (Window = {results["window"]} min)',
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Sensitivity plot saved to: {output_path}")

    return fig


# =============================================================================
# SECTION 14: OUTPUT AND VISUALIZATION
# =============================================================================


def save_results(results: Dict, output_path: str):
    """
    Save experiment results to JSON file.

    Converts numpy arrays to lists for JSON serialization.
    """
    from datetime import datetime

    def _serialize(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: _serialize(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [_serialize(v) for v in obj]
        return obj

    output = {
        "timestamp": datetime.now().isoformat(),
        "windows": results["windows"],
        "config": results.get("config", {}),
        "experiments": {},
    }

    for name, exp_results in results["experiments"].items():
        output["experiments"][name] = [
            {
                "balanced_accuracy": float(r["balanced_accuracy"]),
                "macro_f1": float(r["macro_f1"]),
                "mcc": float(r.get("mcc", 0)),
                "confusion_matrix": _serialize(r.get("confusion_matrix")),
            }
            for r in exp_results
        ]

    # Include significance results if present
    if "significance" in results:
        output["significance"] = {}
        for exp_name, sig_data in results["significance"].items():
            output["significance"][exp_name] = {}
            for window, perm_result in sig_data.items():
                output["significance"][exp_name][window] = {
                    "p_value": float(perm_result["p_value"]),
                    "observed": float(perm_result["observed"]),
                    "null_mean": float(perm_result["null_mean"]),
                    "null_std": float(perm_result["null_std"]),
                    "interpretation": perm_result["interpretation"],
                    "n_permutations": perm_result["n_permutations"],
                }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)


def print_summary(results: Dict, config=None):
    """
    Print formatted summary of results.

    Displays a table of metrics per window and best results per experiment.
    """
    windows = results.get("windows", [])
    experiments = results.get("experiments", {})

    if not windows or not experiments:
        print("No results to summarize.")
        return

    exp_names = list(experiments.keys())

    # Check if MCC is available
    show_mcc = any(
        isinstance(experiments[exp][i], dict) and "mcc" in experiments[exp][i]
        for exp in exp_names
        for i in range(min(len(windows), len(experiments.get(exp, []))))
    )

    # Header
    print("\n" + "=" * 80)
    print("SUMMARY: Performance by Time Window")
    print("=" * 80)

    col_width = 24 if show_mcc else 18
    header = f"\n{'Window':>8} | " + " | ".join(
        [f"{name:^{col_width}}" for name in exp_names]
    )
    subhdr = f"{'(min)':>8} | " + " | ".join(
        [
            (
                "BA".rjust(7)
                + " "
                + "F1".rjust(7)
                + ("" if not show_mcc else " " + "MCC".rjust(7))
            ).ljust(col_width)
            for _ in exp_names
        ]
    )
    print(header)
    print(subhdr)
    print("-" * len(subhdr))

    # Rows
    for i, w in enumerate(windows):
        row_cells = []
        for exp in exp_names:
            exp_list = experiments.get(exp, [])
            if i >= len(exp_list) or exp_list[i] is None:
                cell = "—".center(col_width)
            else:
                r = exp_list[i]
                ba = r.get("balanced_accuracy", float("nan"))
                f1 = r.get("macro_f1", float("nan"))
                if show_mcc:
                    mcc = r.get("mcc", float("nan"))
                    cell = f"{ba:7.3f} {f1:7.3f} {mcc:7.3f}".ljust(col_width)
                else:
                    cell = f"{ba:7.3f} {f1:7.3f}".ljust(col_width)
            row_cells.append(cell)
        print(f"{w:>8} | " + " | ".join(row_cells))

    # Best results
    print("\n" + "=" * 80)
    print("BEST RESULTS (by Balanced Accuracy)")
    print("=" * 80)

    for exp in exp_names:
        exp_list = experiments.get(exp, [])
        L = min(len(windows), len(exp_list))
        if L == 0:
            print(f"\n{exp}: no entries.")
            continue

        ba_list = [
            exp_list[i].get("balanced_accuracy", float("-inf")) for i in range(L)
        ]
        best_idx = int(np.argmax(ba_list))
        best = exp_list[best_idx]
        best_w = windows[best_idx]

        print(f"\n{exp}: Best at {best_w} min")
        print(f"  Balanced Accuracy: {best.get('balanced_accuracy', float('nan')):.3f}")
        print(f"  Macro F1:          {best.get('macro_f1', float('nan')):.3f}")
        if "mcc" in best:
            print(f"  MCC:               {best.get('mcc', float('nan')):+.3f}")
        if "best_classifier" in best and best["best_classifier"]:
            print(f"  Best classifier:   {best['best_classifier']}")
        if "confusion_matrix" in best and best["confusion_matrix"] is not None:
            print(f"  Confusion matrix:\n{best['confusion_matrix']}")

    # Significance results
    significance = results.get("significance")
    if significance:
        print("\n" + "=" * 80)
        print("STATISTICAL SIGNIFICANCE (Permutation Tests)")
        print("=" * 80)

        for exp in exp_names:
            if exp not in significance:
                continue
            print(f"\n{exp}:")
            for window, sig in significance[exp].items():
                p = sig.get("p_value", float("nan"))
                interp = sig.get("interpretation", "")
                print(
                    f"  Window {window} min: p={p:.4f}"
                    + (f" -> {interp}" if interp else "")
                )

    # Stable patterns display
    has_patterns = False
    for exp in exp_names:
        exp_list = experiments.get(exp, [])
        for r in exp_list:
            if isinstance(r, dict) and r.get("stable_patterns"):
                has_patterns = True
                break
        if has_patterns:
            break

    if has_patterns:
        print("\n" + "=" * 80)
        print("DISCOVERED MOTIF PATTERNS (Stability Selection)")
        print("=" * 80)

        for exp in exp_names:
            exp_list = experiments.get(exp, [])
            L = min(len(windows), len(exp_list))

            for i in range(L):
                r = exp_list[i]
                if not isinstance(r, dict):
                    continue
                patterns = r.get("stable_patterns", [])
                fold_patterns = r.get("fold_patterns", [])
                n_folds = len(fold_patterns) if fold_patterns else 0
                if patterns:
                    print(f"\n{exp} @ {windows[i]} min - Top stable patterns:")
                    for pattern, count in patterns[:10]:
                        pattern_str = " → ".join(pattern)
                        stability = count / n_folds if n_folds > 0 else 0
                        print(
                            f"  {pattern_str:30s} (in {count:2d}/{n_folds} folds, stability={stability:.1%})"
                        )

    # Feature importance display
    has_importance = False
    for exp in exp_names:
        exp_list = experiments.get(exp, [])
        for r in exp_list:
            if isinstance(r, dict) and r.get("feature_importance") is not None:
                has_importance = True
                break
        if has_importance:
            break

    if has_importance:
        print("\n" + "=" * 80)
        print("FEATURE IMPORTANCE (Mean |Coefficient| across LOO folds)")
        print("=" * 80)

        for exp in exp_names:
            exp_list = experiments.get(exp, [])
            L = min(len(windows), len(exp_list))

            # Find best result for this experiment
            ba_list = [
                exp_list[i].get("balanced_accuracy", float("-inf"))
                for i in range(L)
                if isinstance(exp_list[i], dict)
            ]
            if not ba_list:
                continue
            best_idx = int(np.argmax(ba_list))
            best = exp_list[best_idx]

            importance = best.get("feature_importance")
            names = best.get("feature_names")
            fold_nonzero = best.get("fold_nonzero_counts")
            n_folds = best.get("n_folds", 0)

            if importance is not None and names is not None:
                print(f"\n{exp} @ {windows[best_idx]} min - Top 20 features:")

                # Sort by importance
                sorted_idx = np.argsort(importance)[::-1]

                # Print top features
                for rank, idx in enumerate(sorted_idx[:20], 1):
                    imp = importance[idx]
                    if imp > 0:
                        if fold_nonzero is not None and n_folds > 0:
                            nz = fold_nonzero[idx]
                            stability = nz / n_folds
                            print(
                                f"  {rank:2d}. {names[idx]:35s} {imp:8.4f}  ({nz}/{n_folds} folds, {stability:.0%})"
                            )
                        else:
                            print(f"  {rank:2d}. {names[idx]:40s} {imp:8.4f}")


def print_feature_importance(
    results: Dict, experiment: str = None, window_idx: int = None
):
    """
    Print detailed feature importance for a specific experiment/window.

    Args:
        results: Results dict from run_experiment
        experiment: Experiment name (defaults to first one with importance)
        window_idx: Window index (defaults to best window)
    """
    experiments = results.get("experiments", {})
    windows = results.get("windows", [])

    if not experiments:
        print("No experiments in results.")
        return

    # Find experiment with importance
    if experiment is None:
        for exp_name, exp_list in experiments.items():
            for r in exp_list:
                if isinstance(r, dict) and r.get("feature_importance") is not None:
                    experiment = exp_name
                    break
            if experiment:
                break

    if experiment not in experiments:
        print(f"Experiment '{experiment}' not found.")
        return

    exp_list = experiments[experiment]
    L = min(len(windows), len(exp_list))

    # Find best window if not specified
    if window_idx is None:
        ba_list = [
            exp_list[i].get("balanced_accuracy", float("-inf"))
            for i in range(L)
            if isinstance(exp_list[i], dict)
        ]
        window_idx = int(np.argmax(ba_list))

    r = exp_list[window_idx]
    importance = r.get("feature_importance")
    names = r.get("feature_names")
    fold_nonzero = r.get("fold_nonzero_counts")
    n_folds = r.get("n_folds", 0)

    if importance is None or names is None:
        print("No feature importance available for this configuration.")
        return

    print(f"\n{'='*80}")
    print(f"FEATURE IMPORTANCE: {experiment} @ {windows[window_idx]} min")
    print(f"(Mean |coefficient| across {n_folds} LOO folds)")
    print(f"{'='*80}")

    if fold_nonzero is not None:
        print(f"{'Rank':<6} {'Feature':<40} {'Mean |Coef|':>12} {'Non-zero':>12}")
        print("-" * 75)
    else:
        print(f"{'Rank':<6} {'Feature':<45} {'Importance':>12}")
        print("-" * 65)

    # Sort by importance
    sorted_idx = np.argsort(importance)[::-1]

    for rank, idx in enumerate(sorted_idx, 1):
        imp = importance[idx]
        marker = (
            "***" if imp > 0.1 else "**" if imp > 0.05 else "*" if imp > 0.01 else ""
        )
        if fold_nonzero is not None:
            nz = fold_nonzero[idx]
            stability = nz / n_folds if n_folds > 0 else 0
            print(
                f"{rank:<6} {names[idx]:<40} {imp:>10.4f} {nz:>4}/{n_folds} ({stability:>5.1%}) {marker}"
            )
        else:
            print(f"{rank:<6} {names[idx]:<45} {imp:>10.4f} {marker}")

    print("\nLegend: *** (>0.1), ** (>0.05), * (>0.01)")
    print("Non-zero: number of LOO folds where this feature had non-zero coefficient")

    # Print motif patterns separately if present
    stable_patterns = r.get("stable_patterns", [])
    if stable_patterns:
        print(f"\n{'='*80}")
        print("STABLE MOTIF PATTERNS")
        print(f"{'='*80}")
        for pattern, count in stable_patterns:
            pattern_str = " → ".join(pattern)
            print(f"  {pattern_str:40s} (found in {count} folds)")


def plot_results(
    results: Dict,
    output_path: Optional[str] = None,
    style_map: Optional[Dict[str, Dict]] = None,
    significance: Optional[Dict[str, Dict[int, str]]] = None,
    presession_baseline: Optional[Dict[str, float]] = None,
    ylim_ba: Tuple[float, float] = (0.0, 0.8),
    ylim_f1: Tuple[float, float] = (0.0, 0.7),
    ylim_mcc: Tuple[float, float] = (-0.2, 0.6),
    figsize: Tuple[float, float] = (18, 5),
    show_chance_line: bool = True,
):
    """
    Generate comparison plots with shared legend.

    Creates a 1x3 grid showing BA, F1, and MCC curves.
    Legend is displayed once below all plots without overlapping x-axis labels.

    Parameters
    ----------
    results : Dict
        Must contain:
        - 'windows': List[float] - time windows in minutes
        - 'experiments': Dict[str, List[Dict]] - metrics per experiment per window

    output_path : str, optional
        If provided, saves figure to this path.

    style_map : Dict[str, Dict], optional
        Maps experiment names to style properties. Each entry can contain:
        - 'color': matplotlib color
        - 'marker': marker style ('o', 's', '^', etc.)
        - 'linestyle': line style ('-', '--', '-.', ':')
        If an experiment is not in the map, a default style is assigned.

    significance : Dict[str, Dict[int, str]], optional
        Statistical significance markers. Structure:
        {
            'experiment_name': {
                window_index: '*',   # p < .05
                window_index: '**',  # p < .01
                window_index: '***', # p < .001
            }
        }
        Markers are displayed above the corresponding data points.

    presession_baseline : Dict[str, float], optional
        Horizontal baseline values for pre-session features. Keys:
        - 'ba': balanced accuracy baseline
        - 'f1': macro F1 baseline
        - 'mcc': MCC baseline
        Displayed as a distinct dashed line labeled "Pre-session baseline".

    ylim_ba, ylim_f1, ylim_mcc : Tuple[float, float]
        Y-axis limits for each subplot.

    figsize : Tuple[float, float]
        Figure dimensions (width, height) in inches.

    show_chance_line : bool
        Whether to show the chance-level baseline (1/3 for BA, 0 for MCC).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The generated figure object.
    """
    windows = results.get("windows", [])
    experiments = results.get("experiments", {})

    if not windows or not experiments:
        raise ValueError("results must contain 'windows' and 'experiments'")

    exp_names = list(experiments.keys())

    # Initialize style_map if not provided
    if style_map is None:
        style_map = {}

    # Default style cycling for experiments not in style_map
    default_markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">", "p"]
    default_colors = [
        "#0072B2",
        "#D55E00",
        "#009E73",
        "#CC79A7",
        "#E69F00",
        "#56B4E9",
        "#F0E442",
        "#000000",
    ]
    default_linestyles = ["-", "--", "-.", ":"]

    def get_style(exp_name: str, idx: int) -> Dict:
        """Get style for an experiment, using style_map or defaults."""
        if exp_name in style_map:
            # Start with defaults, override with style_map entries
            base_style = {
                "color": default_colors[idx % len(default_colors)],
                "marker": default_markers[idx % len(default_markers)],
                "linestyle": "-",
                "linewidth": 2,
                "markersize": 7,
            }
            base_style.update(style_map[exp_name])
            return base_style
        else:
            # Pure default based on index
            return {
                "color": default_colors[idx % len(default_colors)],
                "marker": default_markers[idx % len(default_markers)],
                "linestyle": default_linestyles[
                    (idx // len(default_markers)) % len(default_linestyles)
                ],
                "linewidth": 2,
                "markersize": 7,
            }

    # Create figure with extra bottom margin for legend
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Store lines and labels for shared legend
    legend_lines = []
    legend_labels = []

    # =========================
    # Plot 1: Balanced Accuracy
    # =========================
    ax = axes[0]
    for i, exp in enumerate(exp_names):
        exp_results = experiments[exp]
        ba = [r.get("balanced_accuracy", float("nan")) for r in exp_results]
        style = get_style(exp, i)
        (line,) = ax.plot(windows, ba, **style)

        # Only add to legend once (from first plot)
        legend_lines.append(line)
        legend_labels.append(exp)

        # Add significance markers
        if significance and exp in significance:
            for win_idx, sig_level in significance[exp].items():
                if win_idx < len(ba) and not np.isnan(ba[win_idx]):
                    ax.annotate(
                        sig_level,
                        xy=(windows[win_idx], ba[win_idx]),
                        xytext=(0, 8),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=11,
                        fontweight="bold",
                        color=style["color"],
                    )

    # Chance baseline
    if show_chance_line:
        chance_line = ax.axhline(
            y=1 / 3, color="gray", linestyle="--", alpha=0.7, linewidth=1.5
        )

    # Pre-session baseline
    if presession_baseline and "ba" in presession_baseline:
        presession_line = ax.axhline(
            y=presession_baseline["ba"],
            color="#8B0000",  # Dark red
            linestyle=":",
            alpha=0.9,
            linewidth=2,
        )

    ax.set_xlabel("Time Window (minutes)", fontsize=11)
    ax.set_ylabel("Balanced Accuracy", fontsize=11)
    ax.set_title("Balanced Accuracy", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(ylim_ba)
    ax.set_xlim(min(windows) - 0.5, max(windows) + 0.5)

    # =========================
    # Plot 2: Macro F1
    # =========================
    ax = axes[1]
    for i, exp in enumerate(exp_names):
        exp_results = experiments[exp]
        f1 = [r.get("macro_f1", float("nan")) for r in exp_results]
        style = get_style(exp, i)
        ax.plot(windows, f1, **style)

        # Add significance markers
        if significance and exp in significance:
            for win_idx, sig_level in significance[exp].items():
                if win_idx < len(f1) and not np.isnan(f1[win_idx]):
                    ax.annotate(
                        sig_level,
                        xy=(windows[win_idx], f1[win_idx]),
                        xytext=(0, 8),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=11,
                        fontweight="bold",
                        color=style["color"],
                    )

    # Chance baseline (F1 for random is ~0 with imbalanced classes)
    if show_chance_line:
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.7, linewidth=1.5)

    # Pre-session baseline
    if presession_baseline and "f1" in presession_baseline:
        ax.axhline(
            y=presession_baseline["f1"],
            color="#8B0000",
            linestyle=":",
            alpha=0.9,
            linewidth=2,
        )

    ax.set_xlabel("Time Window (minutes)", fontsize=11)
    ax.set_ylabel("Macro F1 Score", fontsize=11)
    ax.set_title("Macro F1", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(ylim_f1)
    ax.set_xlim(min(windows) - 0.5, max(windows) + 0.5)

    # =========================
    # Plot 3: MCC
    # =========================
    ax = axes[2]
    for i, exp in enumerate(exp_names):
        exp_results = experiments[exp]
        mcc = [r.get("mcc", float("nan")) for r in exp_results]
        style = get_style(exp, i)
        ax.plot(windows, mcc, **style)

        # Add significance markers
        if significance and exp in significance:
            for win_idx, sig_level in significance[exp].items():
                if win_idx < len(mcc) and not np.isnan(mcc[win_idx]):
                    ax.annotate(
                        sig_level,
                        xy=(windows[win_idx], mcc[win_idx]),
                        xytext=(0, 8),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=11,
                        fontweight="bold",
                        color=style["color"],
                    )

    # Chance baseline (MCC = 0 for random)
    if show_chance_line:
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.7, linewidth=1.5)

    # Pre-session baseline
    if presession_baseline and "mcc" in presession_baseline:
        ax.axhline(
            y=presession_baseline["mcc"],
            color="#8B0000",
            linestyle=":",
            alpha=0.9,
            linewidth=2,
        )

    ax.set_xlabel("Time Window (minutes)", fontsize=11)
    ax.set_ylabel("Matthews Correlation Coefficient", fontsize=11)
    ax.set_title("MCC", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(ylim_mcc)
    ax.set_xlim(min(windows) - 0.5, max(windows) + 0.5)

    # =========================
    # Shared legend below plots
    # =========================
    # Add reference lines to legend
    if show_chance_line:
        legend_lines.append(
            plt.Line2D([0], [0], color="gray", linestyle="--", alpha=0.7, linewidth=1.5)
        )
        legend_labels.append("Chance level")

    if presession_baseline:
        legend_lines.append(
            plt.Line2D([0], [0], color="#8B0000", linestyle=":", alpha=0.9, linewidth=2)
        )
        legend_labels.append("Pre-session baseline")

    # Position legend below figure with proper spacing
    fig.legend(
        legend_lines,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=min(len(legend_labels), 6),  # Max 6 columns
        fontsize=10,
        frameon=True,
        fancybox=True,
        shadow=False,
    )

    # Adjust layout to prevent legend overlap
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.18)  # Make room for legend

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to: {output_path}")

    return fig


# =============================================================================
# SECTION 15: MODULE EXPORTS
# =============================================================================

__all__ = [
    # Data structures
    "Revision",
    "WritingPhase",
    "Breaks",
    "Text",
    "TimedEvent",
    # Configuration
    "ExperimentConfig",
    "SensitivityConfig",
    # Preprocessing
    "PreprocessingPipeline",
    # TLX data loading
    "load_tlx_data",
    "get_tlx_data",
    # Feedback data loading
    "load_feedback_eval_data",
    "get_feedback_eval_data",
    "load_feedback_percep_data",
    "get_feedback_percep_data",
    # Event extraction
    "extract_timed_events",
    "extract_pause_events",
    "truncate_events_to_window",
    "events_to_symbols",
    "assign_profile",
    # Feature extraction
    "compute_keystroke_features",
    "compute_tlx_features",
    "compute_dynamic_features",
    "compute_feedback_eval_features",
    "compute_feedback_percep_features",
    "_get_keystroke_feature_names",
    "_get_tlx_feature_names",
    "_get_feedback_eval_feature_names",
    "_get_feedback_percep_feature_names",
    # Motif mining
    "mine_motifs_for_fold",
    "build_motif_features",
    # Evaluation
    "evaluate_families",
    "evaluate_stacked",
    # Main entry points
    "run_experiment",
    "run_sensitivity_analysis",
    "run_significance_tests",
    "permutation_test",
    # Output
    "save_results",
    "print_summary",
    "print_feature_importance",
    "plot_results",
    "plot_sensitivity",
    # Metrics
    "compute_multiclass_mcc",
    "occurs_with_gap",
]
