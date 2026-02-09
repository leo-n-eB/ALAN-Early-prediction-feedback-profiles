"""
test_core.py
============

Unit tests for feedback_user_early_prediction

Run with: pytest test_core.py -v
"""

import pytest
import numpy as np
import json
from pathlib import Path

from feedback_user_early_prediction import (
    # Configuration
    ExperimentConfig,
    SensitivityConfig,
    # Data structures
    TimedEvent,
    # Preprocessing
    PreprocessingPipeline,
    # Feature extraction
    compute_keystroke_features,
    compute_tlx_features,
    compute_dynamic_features,
    compute_feedback_eval_features,
    compute_feedback_percep_features,
    _get_keystroke_feature_names,
    _get_tlx_feature_names,
    _get_feedback_eval_feature_names,
    _get_feedback_percep_feature_names,
    # Event processing
    truncate_events_to_window,
    events_to_symbols,
    # Motif mining
    occurs_with_gap,
    build_motif_features,
    # Metrics
    compute_multiclass_mcc,
    # I/O
    load_tlx_data,
    load_feedback_eval_data,
    load_feedback_percep_data,
)


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def sample_events():
    """Create a simple sequence of activity events for testing.

    Note: Pauses are a separate layer and handled by sample_pause_events.
    """
    return [
        TimedEvent(time=0, duration=5.0, state="writing"),
        TimedEvent(time=7, duration=3.0, state="writing"),
        TimedEvent(time=10, duration=4.0, state="Surface"),
        TimedEvent(time=14, duration=2.0, state="writing"),
        TimedEvent(time=16, duration=3.0, state="Meaning-oriented"),
    ]


@pytest.fixture
def sample_pause_events():
    """Create sample pause events for testing (separate layer from activity)."""
    return [
        TimedEvent(time=5, duration=2.0, state="pause"),
        TimedEvent(time=19, duration=1.0, state="pause"),
    ]


@pytest.fixture
def sample_tlx_data():
    """Create sample TLX data for testing."""
    return {
        1: {
            0: {"mental": 10, "perf": 15, "effort": 12, "frust": 5, "temp": 8},
            1: {"mental": 12, "perf": 14, "effort": 10, "frust": 6, "temp": 7},
            2: {"mental": 11, "perf": 16, "effort": 11, "frust": 4, "temp": 9},
        },
        2: {
            0: {"mental": 8, "perf": 18, "effort": 9, "frust": 3, "temp": 5},
        },
    }


# =============================================================================
# Configuration Tests
# =============================================================================


class TestExperimentConfig:

    def test_default_config(self):
        """Test that default config creates valid instance."""
        config = ExperimentConfig()
        assert config.classifier in ["logreg_l1", "naive_bayes", "both"]
        assert len(config.time_windows_min) > 0

    def test_invalid_classifier_raises(self):
        """Test that invalid classifier raises ValueError."""
        with pytest.raises(ValueError, match="Invalid classifier"):
            ExperimentConfig(classifier="invalid")

    def test_invalid_family_raises(self):
        """Test that invalid feature family raises ValueError."""
        with pytest.raises(ValueError, match="Invalid family"):
            ExperimentConfig(experiment_plan={"individual": ["invalid_family"]})

    def test_experiment_names(self):
        """Test experiment name generation."""
        config = ExperimentConfig(
            experiment_plan={
                "individual": ["keystroke", "tlx"],
                "combined": [["keystroke", "tlx"]],
                "stacked": [(["keystroke"], ["motifs"])],
            }
        )
        names = config.get_experiment_names()
        assert "keystroke" in names
        assert "tlx" in names
        assert "keystroke+tlx" in names
        assert "keystroke|motifs" in names

    def test_profile_thresholds_in_config(self):
        """Test that profile thresholds are configurable."""
        config = ExperimentConfig(
            fv_first_check_ratio=0.8,
            bc_min_checks=5,
            bc_max_interval_sec=120,
        )
        assert config.fv_first_check_ratio == 0.8
        assert config.bc_min_checks == 5
        assert config.bc_max_interval_sec == 120

    def test_normalization_options(self):
        """Test that normalization options are configurable."""
        config = ExperimentConfig(
            normalize=True,
            normalize_method="minmax",
        )
        assert config.normalize == True
        assert config.normalize_method == "minmax"

    def test_feature_selection_options(self):
        """Test that feature selection options are configurable."""
        config = ExperimentConfig(
            feature_selection="kbest",
            k_best=20,
        )
        assert config.feature_selection == "kbest"
        assert config.k_best == 20


# =============================================================================
# Feature Extraction Tests
# =============================================================================


class TestKeystrokeFeatures:

    def test_feature_count(self, sample_events, sample_pause_events):
        """Test that keystroke features return correct count."""
        features, names = compute_keystroke_features(
            sample_events, window_sec=30, pause_events=sample_pause_events
        )
        assert len(features) == 47
        assert len(names) == 47

    def test_empty_events(self):
        """Test handling of empty event list."""
        features, names = compute_keystroke_features([], window_sec=30)
        assert len(features) == 47
        assert all(f == 0 for f in features)

    def test_feature_names_consistent(self):
        """Test that feature names are consistent."""
        names = _get_keystroke_feature_names()
        assert len(names) == 47
        assert len(set(names)) == 47  # All unique

    def test_proportions_sum_to_one(self, sample_events, sample_pause_events):
        """Test that state proportions sum to approximately 1."""
        features, names = compute_keystroke_features(
            sample_events, window_sec=30, pause_events=sample_pause_events
        )
        # First 6 features are proportions (5 activity states + pause)
        proportions = features[:6]
        assert abs(sum(proportions) - 1.0) < 0.01

    def test_pause_features_populated(self, sample_events, sample_pause_events):
        """Test that pause features are correctly populated from pause layer."""
        features, names = compute_keystroke_features(
            sample_events, window_sec=30, pause_events=sample_pause_events
        )
        # Find pause-related features
        pct_pause_idx = names.index("pct_pause")
        n_pause_idx = names.index("n_pause")
        mean_pause_idx = names.index("mean_pause_dur")

        assert features[pct_pause_idx] > 0  # pct_pause should be non-zero
        assert features[n_pause_idx] == 2  # n_pause should be 2
        assert features[mean_pause_idx] == 1.5  # mean of 2.0 and 1.0

    def test_window_truncation(self, sample_events, sample_pause_events):
        """Test that window truncation works correctly."""
        # With 10-second window, should only include first few events
        features_short, _ = compute_keystroke_features(
            sample_events, window_sec=10, pause_events=sample_pause_events
        )
        features_long, _ = compute_keystroke_features(
            sample_events, window_sec=30, pause_events=sample_pause_events
        )
        # Different windows should give different results
        assert not np.allclose(features_short, features_long)


class TestTLXFeatures:

    def test_feature_count(self, sample_tlx_data):
        """Test that TLX features return correct count."""
        features, names = compute_tlx_features(1, tlx_data=sample_tlx_data)
        assert len(features) == 17
        assert len(names) == 17

    def test_missing_student(self, sample_tlx_data):
        """Test handling of missing student ID."""
        features, names = compute_tlx_features(999, tlx_data=sample_tlx_data)
        assert len(features) == 17
        assert all(f == 0 for f in features)

    def test_feature_names_consistent(self):
        """Test that TLX feature names are consistent."""
        names = _get_tlx_feature_names()
        assert len(names) == 17
        assert len(set(names)) == 17


class TestDynamicFeatures:

    def test_feature_count(self, sample_events):
        """Test that dynamic features return correct count."""
        features, names = compute_dynamic_features(sample_events, window_sec=30)
        assert len(features) == 27  # 25 transitions + 2 entropy
        assert len(names) == 27

    def test_transition_probabilities_valid(self, sample_events):
        """Test that transition probabilities are valid (0-1, rows sum to 1)."""
        features, _ = compute_dynamic_features(sample_events, window_sec=30)
        trans_probs = features[:25].reshape(5, 5)

        # All values in [0, 1]
        assert np.all(trans_probs >= 0)
        assert np.all(trans_probs <= 1)

        # Rows sum to 1 (or 0 for unused states)
        row_sums = trans_probs.sum(axis=1)
        for s in row_sums:
            assert s == 0 or abs(s - 1.0) < 0.01


# =============================================================================
# Event Processing Tests
# =============================================================================


class TestEventProcessing:

    def test_truncate_empty(self):
        """Test truncation of empty list."""
        result = truncate_events_to_window([], window_sec=10)
        assert result == []

    def test_truncate_window(self, sample_events):
        """Test that truncation respects window."""
        truncated = truncate_events_to_window(sample_events, window_sec=10)
        # Events starting before t=10 relative to first event
        assert len(truncated) < len(sample_events)
        for e in truncated:
            assert e.time - sample_events[0].time < 10

    def test_events_to_symbols_none(self, sample_events):
        """Test symbol conversion with no tempo."""
        symbols = events_to_symbols(sample_events, tempo_mode="none")
        assert len(symbols) == len(sample_events)
        assert all(s in ["W", "P", "S", "L", "O", "M"] for s in symbols)

    def test_events_to_symbols_binary(self, sample_events):
        """Test symbol conversion with binary tempo."""
        symbols = events_to_symbols(sample_events, tempo_mode="binary")
        assert len(symbols) == len(sample_events)
        assert all("_FAST" in s or "_SLOW" in s for s in symbols)


# =============================================================================
# Motif Mining Tests
# =============================================================================


class TestMotifMining:

    def test_occurs_with_gap_adjacent(self):
        """Test pattern with adjacent symbols."""
        sequence = ["A", "B", "C", "D"]
        assert occurs_with_gap(sequence, ["A", "B"], g_max=0)  # Adjacent - OK
        assert occurs_with_gap(sequence, ["B", "C"], g_max=0)  # Adjacent - OK

    def test_occurs_with_gap_with_gap(self):
        """Test pattern with gap between symbols."""
        sequence = ["A", "B", "C", "D"]
        # A at 0, C at 2 -> 1 symbol (B) between them
        assert not occurs_with_gap(
            sequence, ["A", "C"], g_max=0
        )  # Need 0 between, have 1
        assert occurs_with_gap(sequence, ["A", "C"], g_max=1)  # Allow 1 between - OK
        assert occurs_with_gap(sequence, ["A", "D"], g_max=2)  # Allow 2 between - OK
        assert not occurs_with_gap(sequence, ["A", "D"], g_max=1)  # Need <=1, have 2

    def test_occurs_with_gap_empty(self):
        """Test empty pattern/sequence handling."""
        assert occurs_with_gap(["A", "B"], [], g_max=0)  # Empty pattern
        assert not occurs_with_gap([], ["A"], g_max=0)  # Empty sequence

    def test_build_motif_features_shape(self):
        """Test motif feature matrix shape."""
        sequences = [["A", "B", "C"], ["B", "C", "D"], ["A", "C", "D"]]
        patterns = [("A", "B"), ("B", "C"), ("C", "D")]

        features = build_motif_features(sequences, patterns, g_max=1)

        assert features.shape == (3, 3)  # 3 sequences, 3 patterns
        assert features.dtype == float

    def test_build_motif_features_binary(self):
        """Test that motif features are binary."""
        sequences = [["A", "B", "C"]]
        patterns = [("A", "B"), ("X", "Y")]

        features = build_motif_features(sequences, patterns, g_max=0)

        assert features[0, 0] == 1  # Pattern found
        assert features[0, 1] == 0  # Pattern not found


# =============================================================================
# Metrics Tests
# =============================================================================


class TestMetrics:

    def test_mcc_perfect(self):
        """Test MCC with perfect predictions."""
        y_true = np.array(["A", "A", "B", "B", "C", "C"])
        y_pred = np.array(["A", "A", "B", "B", "C", "C"])

        mcc = compute_multiclass_mcc(y_true, y_pred)
        assert mcc == 1.0

    def test_mcc_random(self):
        """Test MCC with random predictions (should be near 0)."""
        np.random.seed(42)
        y_true = np.array(["A"] * 100 + ["B"] * 100 + ["C"] * 100)
        y_pred = np.random.choice(["A", "B", "C"], size=300)

        mcc = compute_multiclass_mcc(y_true, y_pred)
        assert abs(mcc) < 0.2  # Should be close to 0


# =============================================================================
# I/O Tests
# =============================================================================


class TestIO:

    def test_load_tlx_data(self, tmp_path):
        """Test loading TLX data from JSON."""
        tlx_file = tmp_path / "tlx_test.json"
        data = {
            "description": "Test",
            "dimensions": ["mental", "perf", "effort", "frust", "temp"],
            "data": {
                "1": {
                    "0": {"mental": 10, "perf": 15, "effort": 12, "frust": 5, "temp": 8}
                }
            },
        }
        with open(tlx_file, "w") as f:
            json.dump(data, f)

        loaded = load_tlx_data(str(tlx_file))

        assert 1 in loaded
        assert 0 in loaded[1]
        assert loaded[1][0]["mental"] == 10


# =============================================================================
# Feedback Features Tests
# =============================================================================


class TestFeedbackEvalFeatures:

    @pytest.fixture
    def sample_feedback_eval_data(self):
        """Create sample feedback evaluation data."""
        return {
            1: {
                0: {"q1": 5, "q2": 6, "q3": 4, "q4": 5},
                1: {"q1": 6, "q2": 5, "q3": 5, "q4": 6},
            },
            2: {
                0: {"q1": 3, "q2": 4, "q3": 3, "q4": 2},
            },
        }

    def test_feature_count(self, sample_feedback_eval_data):
        """Test that feedback eval features return correct count."""
        features, names = compute_feedback_eval_features(
            1, feedback_eval_data=sample_feedback_eval_data
        )
        assert len(features) == 14
        assert len(names) == 14

    def test_missing_student(self, sample_feedback_eval_data):
        """Test handling of missing student ID."""
        features, names = compute_feedback_eval_features(
            999, feedback_eval_data=sample_feedback_eval_data
        )
        assert len(features) == 14
        assert all(f == 0 for f in features)

    def test_feature_names_consistent(self):
        """Test that feature names are consistent."""
        names = _get_feedback_eval_feature_names()
        assert len(names) == 14
        assert len(set(names)) == 14


class TestFeedbackPercepFeatures:

    @pytest.fixture
    def sample_feedback_percep_data(self):
        """Create sample feedback perception data."""
        return {
            1: {
                0: {
                    "Ton": {
                        "useful": True,
                        "not_useful": False,
                        "understood": True,
                        "not_understood": False,
                    },
                    "Vocabulaire": {
                        "useful": True,
                        "not_useful": False,
                        "understood": False,
                        "not_understood": False,
                    },
                    "Organisation": {
                        "useful": False,
                        "not_useful": True,
                        "understood": True,
                        "not_understood": False,
                    },
                    "Argumentation": {
                        "useful": False,
                        "not_useful": False,
                        "understood": False,
                        "not_understood": False,
                    },
                    "Correction Linguistique": {
                        "useful": True,
                        "not_useful": False,
                        "understood": True,
                        "not_understood": False,
                    },
                },
            },
        }

    def test_feature_count(self, sample_feedback_percep_data):
        """Test that feedback perception features return correct count."""
        features, names = compute_feedback_percep_features(
            1, feedback_percep_data=sample_feedback_percep_data
        )
        assert len(features) == 14
        assert len(names) == 14

    def test_missing_student(self, sample_feedback_percep_data):
        """Test handling of missing student ID."""
        features, names = compute_feedback_percep_features(
            999, feedback_percep_data=sample_feedback_percep_data
        )
        assert len(features) == 14
        # All zeros when student is missing (no data = no signal)
        assert all(f == 0.0 for f in features)

    def test_feature_names_consistent(self):
        """Test that feature names are consistent."""
        names = _get_feedback_percep_feature_names()
        assert len(names) == 14
        assert len(set(names)) == 14


# =============================================================================
# Preprocessing Pipeline Tests
# =============================================================================


class TestPreprocessingPipeline:

    def test_normalize_standard(self):
        """Test standard normalization (z-score)."""
        config = ExperimentConfig(
            normalize=True, normalize_method="standard", feature_selection=None
        )
        pipeline = PreprocessingPipeline(config)

        X = np.array([[1, 100], [2, 200], [3, 300], [4, 400]])
        y = np.array(["A", "B", "A", "B"])

        X_transformed = pipeline.fit_transform(X, y)

        # Standard scaling should give mean=0, std=1
        assert np.allclose(X_transformed.mean(axis=0), 0, atol=1e-10)
        assert np.allclose(X_transformed.std(axis=0), 1, atol=1e-10)

    def test_normalize_minmax(self):
        """Test min-max normalization (0-1)."""
        config = ExperimentConfig(
            normalize=True, normalize_method="minmax", feature_selection=None
        )
        pipeline = PreprocessingPipeline(config)

        X = np.array([[0, 0], [5, 100], [10, 200]])
        y = np.array(["A", "B", "A"])

        X_transformed = pipeline.fit_transform(X, y)

        # MinMax should give values in [0, 1]
        assert X_transformed.min() >= 0
        assert X_transformed.max() <= 1

    def test_no_normalize(self):
        """Test that normalization can be disabled."""
        config = ExperimentConfig(normalize=False, feature_selection=None)
        pipeline = PreprocessingPipeline(config)

        X = np.array([[1, 100], [2, 200]])
        y = np.array(["A", "B"])

        X_transformed = pipeline.fit_transform(X, y)

        # Should be unchanged
        assert np.allclose(X_transformed, X)

    def test_feature_selection_kbest(self):
        """Test k-best feature selection."""
        config = ExperimentConfig(normalize=True, feature_selection="kbest", k_best=2)
        pipeline = PreprocessingPipeline(config)

        # Create data where first 2 features are informative, rest are noise
        np.random.seed(42)
        n_samples = 50
        X_informative = np.vstack(
            [
                np.random.randn(25, 2) + [0, 0],
                np.random.randn(25, 2) + [2, 2],
            ]
        )
        X_noise = np.random.randn(n_samples, 5)  # 5 noise features
        X = np.hstack([X_informative, X_noise])
        y = np.array(["A"] * 25 + ["B"] * 25)

        X_transformed = pipeline.fit_transform(X, y)

        # Should select exactly k_best features
        assert X_transformed.shape[1] == 2
        assert pipeline.n_features_out_ == 2

    def test_feature_selection_variance(self):
        """Test variance threshold feature selection."""
        config = ExperimentConfig(
            normalize=True, feature_selection="variance", variance_threshold=0.01
        )
        pipeline = PreprocessingPipeline(config)

        # Create data with one constant (zero variance) feature
        X = np.array(
            [
                [1, 5, 10],
                [2, 5, 20],
                [3, 5, 30],
                [4, 5, 40],
            ]
        )
        y = np.array(["A", "B", "A", "B"])

        X_transformed = pipeline.fit_transform(X, y)

        # Constant feature (column 1) should be removed
        assert X_transformed.shape[1] == 2

    def test_transform_uses_fitted_params(self):
        """Test that transform uses parameters fitted on training data."""
        config = ExperimentConfig(
            normalize=True, normalize_method="standard", feature_selection=None
        )
        pipeline = PreprocessingPipeline(config)

        X_train = np.array([[0, 0], [10, 100]])
        y_train = np.array(["A", "B"])

        X_transformed_train = pipeline.fit_transform(X_train, y_train)

        # Test data with same values should give same result
        X_test = np.array([[0, 0]])
        X_transformed_test = pipeline.transform(X_test)

        # The test point [0, 0] should transform to the same value as training [0, 0]
        assert np.allclose(X_transformed_test[0], X_transformed_train[0])


# =============================================================================
# Integration Tests
# =============================================================================


class TestIntegration:

    def test_full_feature_pipeline(
        self, sample_events, sample_pause_events, sample_tlx_data
    ):
        """Test full feature extraction pipeline."""
        # Extract all feature families
        ks_feat, ks_names = compute_keystroke_features(
            sample_events, window_sec=30, pause_events=sample_pause_events
        )
        tlx_feat, tlx_names = compute_tlx_features(1, tlx_data=sample_tlx_data)
        dyn_feat, dyn_names = compute_dynamic_features(sample_events, window_sec=30)

        # Concatenate
        all_features = np.concatenate([ks_feat, tlx_feat, dyn_feat])
        all_names = ks_names + tlx_names + dyn_names

        # 47 keystroke + 17 TLX + 27 markov = 91 total
        assert len(all_features) == 47 + 17 + 27  # 91 total
        assert len(all_names) == len(all_features)
        assert not np.any(np.isnan(all_features))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
