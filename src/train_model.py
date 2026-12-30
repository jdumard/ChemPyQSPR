"""
train_model.py
==============
End-to-End QSPR Pipeline with Selective Feature Scaling and Grid Search.
Applies StandardScaler exclusively to continuous RDKit descriptors using
ColumnTransformer to avoid altering binary Morgan Fingerprints.
Evaluates Ridge, SVR, Random Forest, and XGBoost models using Repeated K-Fold CV.

Model selection relies exclusively on cross-validation results obtained on the
training set. The held-out test set is touched once, at the very end, to report
the generalization performance of the already selected champion model.
"""

# ----------------------------------------------------------------------
# Imports & Configuration
# ----------------------------------------------------------------------
import os
import sys
import json
import logging
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import RepeatedKFold, GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from xgboost import XGBRegressor
import joblib

# Configure Terminal Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# Parameters & Output Setup
# ----------------------------------------------------------------------
INPUT_CSV = "data/processed/featurized_dataset_curated.csv"
TEST_CSV = "data/processed/featurized_dataset_test.csv"
OUTPUT_DIR = "data/processed/model_results_reduced_curated"
MODELS_DIR = "models"
RANDOM_STATE = 42

# Scoring used by GridSearchCV. Hyperparameters are refitted on the metric
# named by SELECTION_METRIC, which is also the metric that ranks the models.
CV_SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2"
}
SELECTION_METRIC = "mae"


# ----------------------------------------------------------------------
# Champion Selection (cross-validation only, no test set involved)
# ----------------------------------------------------------------------
def select_champion(cv_results: list[dict]) -> dict:
    """
    Selects the champion model from cross-validation results alone.

    The candidate with the lowest cross-validated MAE wins; ties are broken by
    the higher cross-validated R2. This function deliberately accepts only
    cross-validation metrics, so that no test set result can influence the
    choice of model.

    Parameters
    ----------
    cv_results : list[dict] -- One entry per candidate, each containing the keys
                               'Model', 'CV_MAE (deg C)' and 'CV_R2'.

    Returns
    -------
    dict -- The winning entry, as given.

    Raises
    ------
    ValueError -- If no candidate is supplied, or an entry misses a metric.
    """
    if not cv_results:
        raise ValueError("No candidate models were evaluated.")

    required_keys = {"Model", "CV_MAE (deg C)", "CV_R2"}
    for entry in cv_results:
        missing = required_keys - set(entry)
        if missing:
            raise ValueError(
                f"Candidate {entry.get('Model', '<unnamed>')} is missing "
                f"cross-validation metrics: {sorted(missing)}"
            )

    return min(
        cv_results,
        key=lambda entry: (entry["CV_MAE (deg C)"], -entry["CV_R2"])
    )


# ----------------------------------------------------------------------
# Candidate Models
# ----------------------------------------------------------------------
def build_model_configs(preprocessor, random_state: int = RANDOM_STATE) -> dict:
    """
    Builds the candidate pipelines and their hyperparameter grids.

    Every candidate receives the same preprocessor, so that the four algorithms
    are compared on an identical feature representation: scaled continuous
    descriptors and variance-filtered Morgan fingerprint bits. Scaling is
    neutral for tree-based models, while the variance filter must be applied to
    all of them for the comparison to be meaningful.

    Parameters
    ----------
    preprocessor  : ColumnTransformer -- Shared preprocessing step.
    random_state  : int               -- Seed shared by every estimator.

    Returns
    -------
    dict -- Model name mapped to its 'pipeline' and 'param_grid'.
    """
    estimators = {
        "Ridge Regression": (
            Ridge(random_state=random_state),
            {"model__alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0]}
        ),
        "Support Vector Regressor (SVR)": (
            SVR(kernel="rbf"),
            {
                "model__C": [10.0, 50.0, 100.0],
                "model__epsilon": [0.1, 1.0, 2.0],
                "model__gamma": ["scale", "auto"]
            }
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=random_state, n_jobs=-1),
            {
                "model__n_estimators": [50, 100, 150],
                "model__max_depth": [4, 5, 6],
                "model__min_samples_split": [2, 3],
                "model__min_samples_leaf": [1, 2],
                "model__max_features": [0.6, 0.8, 1.0]
            }
        ),
        "XGBoost": (
            XGBRegressor(random_state=random_state, n_jobs=-1, verbosity=0),
            {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [3, 4, 5],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__reg_lambda": [1.0, 3.0, 5.0],
                "model__subsample": [0.7, 0.9]
            }
        )
    }

    return {
        name: {
            "pipeline": Pipeline([
                ("preprocessor", preprocessor),
                ("model", estimator)
            ]),
            "param_grid": param_grid
        }
        for name, (estimator, param_grid) in estimators.items()
    }


# ----------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------
def main():
    # ------------------------------------------------------------------
    # 1. Load & Prepare Dataset
    # ------------------------------------------------------------------
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    log.info("=" * 75)
    log.info("ChemPyQSPR - Hyperparameter Grid Search & Model Evaluation")
    log.info("=" * 75)

    if not os.path.exists(INPUT_CSV):
        log.error("Input dataset '%s' not found. Aborting execution.", INPUT_CSV)
        sys.exit(1)

    if not os.path.exists(TEST_CSV):
        log.error("Held-out test dataset '%s' not found.", TEST_CSV)
        log.error("Run 'python src/data_split.py' and 'python src/remove_outliers.py' first.")
        sys.exit(1)

    log.info("Loading curated training set from: %s", INPUT_CSV)
    df = pd.read_csv(INPUT_CSV)

    log.info("Loading held-out test set from   : %s", TEST_CSV)
    df_test_raw = pd.read_csv(TEST_CSV)

    target_col = 'flash_point'
    if target_col not in df.columns:
        possible_targets = [c for c in df.columns if 'flash' in c.lower()]
        if possible_targets:
            target_col = possible_targets[0]
        else:
            log.error("Target column for Flash Point not found.")
            sys.exit(1)

    ignore_cols = ['name', 'smiles', target_col, 'cid', 'cas',
                   'primary_functional_group', 'all_functional_groups']
    feature_cols = [col for col in df.columns if col not in ignore_cols]

    # Clean and extract numerical data
    df_clean = df[feature_cols + [target_col]].apply(pd.to_numeric, errors='coerce').dropna()
    X_train = df_clean[feature_cols]
    y_train = df_clean[target_col].values

    missing_in_test = [c for c in feature_cols + [target_col] if c not in df_test_raw.columns]
    if missing_in_test:
        log.error("The test set is missing %d expected column(s), e.g. %s.",
                  len(missing_in_test), missing_in_test[:3])
        sys.exit(1)

    df_test_clean = df_test_raw[feature_cols + [target_col]].apply(pd.to_numeric, errors='coerce').dropna()
    X_test = df_test_clean[feature_cols]
    y_test = df_test_clean[target_col].values

    # Kept for logging and for the variance-threshold report below
    X = X_train
    y = y_train

    # ------------------------------------------------------------------
    # 2. Identify Feature Subsets for Selective Preprocessing
    # ------------------------------------------------------------------
    # Separate continuous physical-chemical descriptors from binary Morgan fingerprints
    continuous_cols = [c for c in feature_cols if not c.startswith("fp_")]
    fingerprint_cols = [c for c in feature_cols if c.startswith("fp_")]

    log.info("Training set loaded successfully: N = %d valid compounds", len(df_clean))
    log.info("Target Variable : '%s' (Min: %.2f deg C | Mean: %.2f deg C | Max: %.2f deg C)",
             target_col, y.min(), y.mean(), y.max())
    log.info("Feature Breakdown : %d Continuous Descriptors | %d Morgan Fingerprint Bits",
             len(continuous_cols), len(fingerprint_cols))

    # Evaluate VarianceThreshold filter stats for explicit logging
    fp_selector_check = VarianceThreshold(threshold=0.01)
    fp_selector_check.fit(X[fingerprint_cols])
    retained_fp_count = int(fp_selector_check.get_support().sum())
    discarded_fp_count = len(fingerprint_cols) - retained_fp_count
    total_retained_features = len(continuous_cols) + retained_fp_count

    log.info("Variance Filtering: Discarded %d low-variance fingerprint bits (< 1.0%% variance) | Retained %d total features (%d continuous + %d fingerprints)",
             discarded_fp_count, total_retained_features, len(continuous_cols), retained_fp_count)

    # ColumnTransformer: Scale continuous descriptors, apply VarianceThreshold to binary fingerprints
    preprocessor = ColumnTransformer(
        transformers=[
            ("num_scaler", StandardScaler(), continuous_cols),
            ("fp_selector", VarianceThreshold(threshold=0.01), fingerprint_cols)
        ],
        remainder="drop"
    )

    # ------------------------------------------------------------------
    # 3. Train / Test Sets (split created once by src/data_split.py)
    # ------------------------------------------------------------------
    log.info("Data split: %d training compounds | %d test compounds",
             len(y_train), len(y_test))
    log.info("The split was fixed before curation; the test set is evaluated once, after model selection.")

    # ------------------------------------------------------------------
    # 4. Cross-Validation & Hyperparameter Grids Definition
    # ------------------------------------------------------------------
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)

    # Estimators & Hyperparameter Grids (identical preprocessing for all)
    models_grid_config = build_model_configs(preprocessor, random_state=RANDOM_STATE)

    # ------------------------------------------------------------------
    # 5. Execute GridSearchCV on the Training Set (no test data involved)
    # ------------------------------------------------------------------
    log.info("-" * 75)
    log.info("Starting GridSearchCV across models using Repeated 5-Fold (5 repeats)...")
    log.info("Hyperparameters and champion are selected by cross-validated MAE.")
    log.info("All candidates share the same preprocessing: %d features before variance filtering.",
             len(feature_cols))
    log.info("-" * 75)

    results = []
    best_estimators = {}

    for name, config in models_grid_config.items():
        log.info("Running Grid Search for: %s...", name)

        grid = GridSearchCV(
            estimator=config["pipeline"],
            param_grid=config["param_grid"],
            cv=rkf,
            scoring=CV_SCORING,
            refit=SELECTION_METRIC,
            n_jobs=-1
        )

        # Fit Grid Search on Training Set
        grid.fit(X_train, y_train)

        best_index = grid.best_index_
        best_params = grid.best_params_
        best_pipe = grid.best_estimator_
        best_estimators[name] = best_pipe

        # Cross-validated metrics of the best hyperparameter set.
        # The negated scorers are converted back to their natural orientation.
        cv_mae = -grid.cv_results_["mean_test_mae"][best_index]
        cv_rmse = -grid.cv_results_["mean_test_rmse"][best_index]
        cv_r2 = grid.cv_results_["mean_test_r2"][best_index]
        cv_mae_std = grid.cv_results_["std_test_mae"][best_index]

        log.info("  * CV MAE       : %.2f deg C (std %.2f)", cv_mae, cv_mae_std)
        log.info("  * CV RMSE      : %.2f deg C", cv_rmse)
        log.info("  * CV R2        : %.4f", cv_r2)
        log.info("  * Best Params  : %s", best_params)

        clean_params = {k.split("__")[1]: v for k, v in best_params.items()}

        results.append({
            "Model": name,
            "CV_MAE (deg C)": round(float(cv_mae), 2),
            "CV_MAE_Std (deg C)": round(float(cv_mae_std), 2),
            "CV_RMSE (deg C)": round(float(cv_rmse), 2),
            "CV_R2": round(float(cv_r2), 4),
            "Best_Parameters": json.dumps(clean_params)
        })

    # ------------------------------------------------------------------
    # 6. Champion Selection from Cross-Validation Results
    # ------------------------------------------------------------------
    champion_entry = select_champion(results)
    champion_name = champion_entry["Model"]
    champion_pipeline = best_estimators[champion_name]

    results_df = (
        pd.DataFrame(results)
        .sort_values(by="CV_MAE (deg C)", ascending=True)
        .reset_index(drop=True)
    )

    log.info("=" * 75)
    log.info("Cross-validation ranking (training set only):\n\n%s\n",
             results_df[["Model", "CV_MAE (deg C)", "CV_RMSE (deg C)", "CV_R2"]].to_string(index=False))
    log.info("CHAMPION MODEL : %s (selected by cross-validated MAE)", champion_name)

    # ------------------------------------------------------------------
    # 7. Single Evaluation of the Champion on the Held-Out Test Set
    # ------------------------------------------------------------------
    log.info("-" * 75)
    log.info("Evaluating the champion on the held-out test set (reporting only)...")

    y_pred_test = champion_pipeline.predict(X_test)

    test_metrics = {
        "Test_MAE (deg C)": round(float(mean_absolute_error(y_test, y_pred_test)), 2),
        "Test_RMSE (deg C)": round(float(root_mean_squared_error(y_test, y_pred_test)), 2),
        "Test_R2": round(float(r2_score(y_test, y_pred_test)), 4)
    }

    log.info("  * Test MAE     : %.2f deg C", test_metrics["Test_MAE (deg C)"])
    log.info("  * Test RMSE    : %.2f deg C", test_metrics["Test_RMSE (deg C)"])
    log.info("  * Test R2      : %.4f", test_metrics["Test_R2"])
    log.info("These test metrics were NOT used to select the model or its hyperparameters.")

    # ------------------------------------------------------------------
    # 8. Results Compilation & Export
    # ------------------------------------------------------------------
    metrics_csv_path = os.path.join(OUTPUT_DIR, "model_metrics_gridsearch.csv")
    metrics_json_path = os.path.join(OUTPUT_DIR, "model_metrics_gridsearch.json")

    results_df.to_csv(metrics_csv_path, index=False)

    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "n_continuous_features": int(len(continuous_cols)),
            "n_fingerprint_features": int(len(fingerprint_cols)),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "cv_scheme": "RepeatedKFold (5 splits, 5 repeats)",
            "selection_metric": f"cross-validated {SELECTION_METRIC.upper()}",
            "champion_model": champion_name,
            "cross_validation_results": results_df.to_dict(orient="records"),
            "champion_test_metrics": test_metrics
        }, f, indent=2)

    log.info("Metrics saved at  : %s", metrics_csv_path)

    # ------------------------------------------------------------------
    # 9. Champion Model Artifacts Serialization (models/)
    # ------------------------------------------------------------------
    os.makedirs(MODELS_DIR, exist_ok=True)

    best_model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    feature_cols_path = os.path.join(MODELS_DIR, "feature_cols.pkl")
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")

    # 1. Save Champion Pipeline (self-contained with preprocessor and model)
    joblib.dump(champion_pipeline, best_model_path)
    log.info("Saved champion model pipeline to: %s", best_model_path)

    # 2. Save Feature Columns List (ordered feature names expected by inference)
    joblib.dump(feature_cols, feature_cols_path)
    log.info("Saved feature columns list to   : %s (%d features)", feature_cols_path, len(feature_cols))

    # 3. Fit and Save Standalone StandardScaler (for fallback/bare estimators)
    standalone_scaler = StandardScaler()
    standalone_scaler.fit(X_train)
    joblib.dump(standalone_scaler, scaler_path)
    log.info("Saved fitted StandardScaler to  : %s", scaler_path)

    # Also save copies into OUTPUT_DIR for experiment tracking
    joblib.dump(champion_pipeline, os.path.join(OUTPUT_DIR, "best_model.pkl"))
    joblib.dump(feature_cols, os.path.join(OUTPUT_DIR, "feature_cols.pkl"))
    joblib.dump(standalone_scaler, os.path.join(OUTPUT_DIR, "scaler.pkl"))

    log.info("=" * 75)


if __name__ == "__main__":
    main()
