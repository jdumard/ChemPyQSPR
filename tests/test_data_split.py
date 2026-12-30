"""
test_data_split.py
==================
Verifies the canonical train / test split: it is reproducible, disjoint, and
stored in a form every pipeline step can read.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import data_split


def sample_dataset(n_compounds: int = 120) -> pd.DataFrame:
    """Builds a small featurized dataset with unique SMILES."""
    rng = np.random.default_rng(7)
    return pd.DataFrame({
        "smiles": [f"C{'C' * (i % 9)}O{i}" for i in range(n_compounds)],
        "flash_point": rng.uniform(-40, 200, n_compounds),
        "MW": rng.uniform(40, 350, n_compounds),
        "fp_1": rng.integers(0, 2, n_compounds)
    })


def test_split_is_disjoint_and_complete():
    """Every compound lands on exactly one side."""
    df = sample_dataset()
    train, test = data_split.make_split(df, test_size=0.2, random_state=42)

    assert set(train) & set(test) == set()
    assert set(train) | set(test) == set(df["smiles"])


def test_split_respects_the_requested_proportion():
    """A 20% test size holds out about one fifth of the compounds."""
    df = sample_dataset(n_compounds=200)
    train, test = data_split.make_split(df, test_size=0.2, random_state=42)

    assert len(test) == 40
    assert len(train) == 160


def test_split_is_reproducible():
    """The same seed gives the same split; a different seed does not."""
    df = sample_dataset()

    first_train, first_test = data_split.make_split(df, random_state=42)
    again_train, again_test = data_split.make_split(df, random_state=42)
    other_train, other_test = data_split.make_split(df, random_state=7)

    assert first_train == again_train
    assert first_test == again_test
    assert first_test != other_test


def test_split_survives_a_round_trip_on_disk(tmp_path):
    """Saving and loading the split returns the same compounds."""
    df = sample_dataset()
    train, test = data_split.make_split(df)

    data_split.save_split(train, test, split_dir=str(tmp_path))
    loaded_train, loaded_test = data_split.load_split(str(tmp_path))

    assert loaded_train == set(train)
    assert loaded_test == set(test)
    assert (tmp_path / "split_manifest.json").exists()


def test_loading_a_missing_split_is_an_error(tmp_path):
    """A missing split must stop the pipeline with a clear message."""
    with pytest.raises(FileNotFoundError, match="data_split.py"):
        data_split.load_split(str(tmp_path / "absent"))


def test_overlapping_split_files_are_rejected(tmp_path):
    """A corrupt split where a compound sits on both sides is refused."""
    pd.DataFrame({"smiles": ["CCO", "CCC"]}).to_csv(tmp_path / "train_smiles.csv", index=False)
    pd.DataFrame({"smiles": ["CCO"]}).to_csv(tmp_path / "test_smiles.csv", index=False)

    with pytest.raises(ValueError, match="corrupt"):
        data_split.load_split(str(tmp_path))


def test_partition_by_split_separates_the_dataframe(tmp_path):
    """A dataframe is partitioned exactly as the stored split says."""
    df = sample_dataset()
    train, test = data_split.make_split(df)
    data_split.save_split(train, test, split_dir=str(tmp_path))

    df_train, df_test = data_split.partition_by_split(df, split_dir=str(tmp_path))

    assert set(df_train["smiles"]) == set(train)
    assert set(df_test["smiles"]) == set(test)
    assert len(df_train) + len(df_test) == len(df)
