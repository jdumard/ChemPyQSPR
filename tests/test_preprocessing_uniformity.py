"""
test_preprocessing_uniformity.py
================================
Verifies that every candidate algorithm is compared on the same feature
representation, and that the comparison is not biased by preprocessing
applied to some models only.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler

# Import the training module
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import train_model


def build_preprocessor() -> tuple[ColumnTransformer, pd.DataFrame, np.ndarray]:
    """Builds a small dataset with continuous descriptors and fingerprint bits."""
    rng = np.random.default_rng(0)
    n_samples = 40

    frame = pd.DataFrame({
        "MW": rng.uniform(50, 300, n_samples),
        "LogP": rng.uniform(-1, 5, n_samples),
        # One informative bit and one constant bit, removed by the variance filter
        "fp_1": rng.integers(0, 2, n_samples),
        "fp_2": np.zeros(n_samples, dtype=int)
    })

    continuous_cols = ["MW", "LogP"]
    fingerprint_cols = ["fp_1", "fp_2"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num_scaler", StandardScaler(), continuous_cols),
            ("fp_selector", VarianceThreshold(threshold=0.01), fingerprint_cols)
        ],
        remainder="drop"
    )

    target = frame["MW"] * 0.3 + rng.normal(0, 1, n_samples)
    return preprocessor, frame, target.to_numpy()


def test_every_candidate_uses_the_preprocessor():
    """No algorithm may skip the shared preprocessing step."""
    preprocessor, _, _ = build_preprocessor()
    configs = train_model.build_model_configs(preprocessor)

    assert set(configs) == {
        "Ridge Regression",
        "Support Vector Regressor (SVR)",
        "Random Forest",
        "XGBoost"
    }

    for name, config in configs.items():
        step_names = [step for step, _ in config["pipeline"].steps]
        assert step_names == ["preprocessor", "model"], f"{name} has steps {step_names}"


def test_all_candidates_see_the_same_number_of_features():
    """After preprocessing, every candidate is fitted on the same matrix width."""
    preprocessor, frame, target = build_preprocessor()
    configs = train_model.build_model_configs(preprocessor)

    widths = set()
    for config in configs.values():
        pipeline = config["pipeline"]
        pipeline.fit(frame, target)
        transformed = pipeline.named_steps["preprocessor"].transform(frame)
        widths.add(transformed.shape[1])

    # 2 continuous descriptors + 1 surviving fingerprint bit
    assert widths == {3}


def test_hyperparameter_grids_address_the_model_step():
    """Grid keys must target the estimator inside the pipeline."""
    preprocessor, _, _ = build_preprocessor()
    configs = train_model.build_model_configs(preprocessor)

    for name, config in configs.items():
        assert config["param_grid"], f"{name} has an empty grid"
        for key in config["param_grid"]:
            assert key.startswith("model__"), f"{name} has grid key {key}"
