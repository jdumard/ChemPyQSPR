"""
test_split_isolation.py
=======================
Verifies that the held-out test compounds take no part in residual analysis,
statistical curation or model selection.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import data_split
import remove_outliers
import cross_validation_and_residuals as cv_residuals


def featurized_dataset() -> pd.DataFrame:
    """A small featurized dataset with valid, simple organic SMILES."""
    smiles = [
        "CCO", "CCC", "CCCC", "CCCCC", "CCCCCC", "CCCCCCC",
        "CC(C)=O", "CCOC", "CCOCC", "CC(=O)O", "CCCCO", "CCCO",
        "CC(C)O", "CCCCCCCC", "c1ccccc1", "Cc1ccccc1", "CCCCCCCCC", "CCN",
        "CCCN", "CCCCN"
    ]
    rng = np.random.default_rng(3)

    return pd.DataFrame({
        "name": [f"compound_{i}" for i in range(len(smiles))],
        "smiles": smiles,
        "primary_functional_group": ["alkane"] * len(smiles),
        "flash_point": rng.uniform(-20, 150, len(smiles)).round(2),
        "MW": rng.uniform(40, 200, len(smiles)).round(2),
        "fp_1": rng.integers(0, 2, len(smiles)),
        "fp_2": rng.integers(0, 2, len(smiles))
    })


def prepare_workspace(tmp_path) -> tuple:
    """Writes a dataset and its split into a temporary workspace."""
    df = featurized_dataset()

    dataset_path = tmp_path / "featurized_dataset.csv"
    df.to_csv(dataset_path, index=False)

    split_dir = tmp_path / "split"
    train, test = data_split.make_split(df, test_size=0.25, random_state=42)
    data_split.save_split(train, test, split_dir=str(split_dir))

    return df, dataset_path, split_dir, set(train), set(test)


def test_residual_analysis_sees_only_training_compounds(tmp_path):
    """The OOF residual analysis must load the training split alone."""
    _, dataset_path, split_dir, train_smiles, test_smiles = prepare_workspace(tmp_path)

    _, _, df_meta, _, _ = cv_residuals.load_and_prepare_data(
        str(dataset_path), split_dir=str(split_dir)
    )

    loaded = set(df_meta["smiles"])
    assert loaded == train_smiles
    assert loaded & test_smiles == set()


def test_statistical_curation_never_removes_test_compounds(tmp_path):
    """A test compound flagged as a residual outlier must survive curation."""
    df, dataset_path, split_dir, train_smiles, test_smiles = prepare_workspace(tmp_path)

    flagged_train = sorted(train_smiles)[0]
    flagged_test = sorted(test_smiles)[0]

    # A residuals file that flags one compound on each side of the split.
    residuals_path = tmp_path / "residuals.csv"
    pd.DataFrame({
        "smiles": [flagged_train, flagged_test],
        "residual": [120.0, -130.0],
        "std_residual": [4.5, -4.8]
    }).to_csv(residuals_path, index=False)

    curated_path = tmp_path / "curated.csv"
    test_output_path = tmp_path / "test_set.csv"

    remove_outliers.AUDIT_LOG_CSV = str(tmp_path / "audit.csv")
    remove_outliers.SUMMARY_JSON = str(tmp_path / "summary.json")

    remove_outliers.run_outlier_curation_pipeline(
        enable_radicals=False,
        enable_physchem=False,
        enable_statistical=True,
        input_featurized_csv=str(dataset_path),
        input_fg_csv=str(tmp_path / "absent_fg.csv"),
        output_featurized_csv=str(curated_path),
        output_fg_csv=str(tmp_path / "curated_fg.csv"),
        output_test_csv=str(test_output_path),
        residuals_csv=str(residuals_path),
        split_dir=str(split_dir),
        output_dir=str(tmp_path / "curation_results")
    )

    curated = pd.read_csv(curated_path)
    held_out = pd.read_csv(test_output_path)

    # The training outlier was removed, the test one was kept.
    assert flagged_train not in set(curated["smiles"])
    assert flagged_test in set(held_out["smiles"])

    # Curated and held-out sets stay disjoint and never grow.
    assert set(curated["smiles"]) & set(held_out["smiles"]) == set()
    assert set(curated["smiles"]) <= train_smiles
    assert set(held_out["smiles"]) == test_smiles
    assert len(curated) + len(held_out) == len(df) - 1


def test_train_model_no_longer_splits_the_data():
    """train_model must consume the stored split instead of making its own."""
    source = (PROJECT_ROOT / "src" / "train_model.py").read_text(encoding="utf-8")

    assert "train_test_split" not in source
    assert "featurized_dataset_test.csv" in source
