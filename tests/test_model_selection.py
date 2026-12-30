"""
test_model_selection.py
=======================
Verifies that the champion model is selected from cross-validation results
only, and that test set metrics cannot influence the choice.
"""

from pathlib import Path
import sys

import pytest

# Import the training module
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import train_model


def candidate(name: str, cv_mae: float, cv_r2: float) -> dict:
    """Builds a cross-validation result entry for one candidate model."""
    return {
        "Model": name,
        "CV_MAE (deg C)": cv_mae,
        "CV_MAE_Std (deg C)": 0.5,
        "CV_RMSE (deg C)": cv_mae * 1.5,
        "CV_R2": cv_r2,
        "Best_Parameters": "{}"
    }


def test_champion_is_the_lowest_cross_validated_mae():
    """The winner is the candidate with the lowest CV MAE."""
    results = [
        candidate("Ridge Regression", cv_mae=20.8, cv_r2=0.75),
        candidate("Support Vector Regressor (SVR)", cv_mae=14.2, cv_r2=0.89),
        candidate("XGBoost", cv_mae=15.4, cv_r2=0.88)
    ]

    assert train_model.select_champion(results)["Model"] == "Support Vector Regressor (SVR)"


def test_champion_ignores_test_set_metrics():
    """A better test score must not promote a candidate with a worse CV MAE."""
    weaker_in_cv = candidate("XGBoost", cv_mae=15.4, cv_r2=0.88)
    weaker_in_cv["Test_R2"] = 0.99
    weaker_in_cv["Test_MAE (deg C)"] = 5.0

    stronger_in_cv = candidate("Support Vector Regressor (SVR)", cv_mae=14.2, cv_r2=0.89)
    stronger_in_cv["Test_R2"] = 0.80
    stronger_in_cv["Test_MAE (deg C)"] = 22.0

    results = [weaker_in_cv, stronger_in_cv]

    assert train_model.select_champion(results)["Model"] == "Support Vector Regressor (SVR)"


def test_tie_on_mae_is_broken_by_cross_validated_r2():
    """With equal CV MAE, the higher CV R2 wins."""
    results = [
        candidate("Random Forest", cv_mae=16.0, cv_r2=0.82),
        candidate("XGBoost", cv_mae=16.0, cv_r2=0.86)
    ]

    assert train_model.select_champion(results)["Model"] == "XGBoost"


def test_empty_candidate_list_is_rejected():
    """Selecting a champion without candidates is an error, not a silent choice."""
    with pytest.raises(ValueError, match="No candidate models"):
        train_model.select_champion([])


def test_candidate_without_cross_validation_metrics_is_rejected():
    """A candidate carrying only test metrics cannot be selected."""
    test_only = {
        "Model": "XGBoost",
        "Test_R2": 0.99,
        "Test_MAE (deg C)": 5.0
    }

    with pytest.raises(ValueError, match="missing"):
        train_model.select_champion([test_only])


def test_selection_metric_is_cross_validated_mae():
    """The module selects hyperparameters and models by cross-validated MAE."""
    assert train_model.SELECTION_METRIC == "mae"
    assert train_model.CV_SCORING[train_model.SELECTION_METRIC] == "neg_mean_absolute_error"


def test_importing_the_module_does_not_train():
    """Importing train_model must not run the pipeline (it is guarded by main)."""
    source = (PROJECT_ROOT / "src" / "train_model.py").read_text(encoding="utf-8")

    assert 'if __name__ == "__main__":' in source
    assert hasattr(train_model, "main")
