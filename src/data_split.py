"""
data_split.py
=============
Creates and persists the single train / test split used by the whole ChemPyQSPR
pipeline.

The split is produced once, before any curation or residual analysis, and is
stored as two lists of canonical SMILES. Every downstream script reads those
lists instead of splitting the data again, which guarantees that no compound of
the test set influences residual analysis, outlier curation, hyperparameter
search or model selection.

Usage:
  python src/data_split.py
  python src/data_split.py --test-size 0.2 --random-state 42
"""

# ----------------------------------------------------------------------
# Imports & Configuration
# ----------------------------------------------------------------------
import os
import sys
import json
import logging
import argparse
import hashlib
from datetime import datetime, timezone

import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# Paths & Default Parameters
# ----------------------------------------------------------------------
INPUT_CSV = "data/processed/featurized_dataset.csv"
SPLIT_DIR = "data/processed/split"
TRAIN_SMILES_CSV = os.path.join(SPLIT_DIR, "train_smiles.csv")
TEST_SMILES_CSV = os.path.join(SPLIT_DIR, "test_smiles.csv")
SPLIT_MANIFEST_JSON = os.path.join(SPLIT_DIR, "split_manifest.json")

RANDOM_STATE = 42
TEST_SIZE = 0.20
SMILES_COL = "smiles"
TARGET_COL = "flash_point"


# ======================================================================
# Section 1 -- Split Creation
# ======================================================================

def make_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    smiles_col: str = SMILES_COL,
    target_col: str = TARGET_COL
) -> tuple[list[str], list[str]]:
    """
    Splits compounds into a training and a held-out test set.

    The split is stratified by flash point quartiles and keyed on canonical
    SMILES, so that the same compound can never appear on both sides.

    Returns
    -------
    train_smiles, test_smiles : list[str] -- Sorted, disjoint SMILES lists.
    """
    for column in (smiles_col, target_col):
        if column not in df.columns:
            raise ValueError(f"Column '{column}' not found in the dataset.")

    frame = df[[smiles_col, target_col]].copy()
    frame[target_col] = pd.to_numeric(frame[target_col], errors="coerce")
    frame = frame.dropna(subset=[smiles_col, target_col])
    frame = frame.drop_duplicates(subset=[smiles_col]).reset_index(drop=True)

    if len(frame) < 10:
        raise ValueError(
            f"Only {len(frame)} usable compounds; too few to build a split."
        )

    bins = pd.qcut(frame[target_col], q=4, labels=False, duplicates="drop")

    train_frame, test_frame = train_test_split(
        frame,
        test_size=test_size,
        random_state=random_state,
        stratify=bins
    )

    return (
        sorted(train_frame[smiles_col].tolist()),
        sorted(test_frame[smiles_col].tolist())
    )


# ======================================================================
# Section 2 -- Persistence
# ======================================================================

def save_split(
    train_smiles: list[str],
    test_smiles: list[str],
    split_dir: str = SPLIT_DIR,
    source_csv: str = INPUT_CSV,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE
) -> None:
    """Writes both SMILES lists and a manifest describing how they were made."""
    os.makedirs(split_dir, exist_ok=True)

    train_path = os.path.join(split_dir, os.path.basename(TRAIN_SMILES_CSV))
    test_path = os.path.join(split_dir, os.path.basename(TEST_SMILES_CSV))
    manifest_path = os.path.join(split_dir, os.path.basename(SPLIT_MANIFEST_JSON))

    pd.DataFrame({SMILES_COL: train_smiles}).to_csv(train_path, index=False)
    pd.DataFrame({SMILES_COL: test_smiles}).to_csv(test_path, index=False)

    manifest = {
        "schema_version": 1,
        "split_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_csv": source_csv,
        "source_sha256": _sha256_or_none(source_csv),
        "test_size": test_size,
        "random_state": random_state,
        "stratified_by": "flash point quartiles",
        "n_train": len(train_smiles),
        "n_test": len(test_smiles)
    }

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)

    log.info("Saved training SMILES  : %s (%d compounds)", train_path, len(train_smiles))
    log.info("Saved test SMILES      : %s (%d compounds)", test_path, len(test_smiles))
    log.info("Saved split manifest   : %s", manifest_path)


def load_split(split_dir: str = SPLIT_DIR) -> tuple[set[str], set[str]]:
    """
    Reads the persisted split.

    Raises
    ------
    FileNotFoundError -- If the split has not been created yet.
    """
    train_path = os.path.join(split_dir, os.path.basename(TRAIN_SMILES_CSV))
    test_path = os.path.join(split_dir, os.path.basename(TEST_SMILES_CSV))

    for path in (train_path, test_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Split file '{path}' not found. "
                "Run 'python src/data_split.py' before the rest of the pipeline."
            )

    train_smiles = set(pd.read_csv(train_path)[SMILES_COL].dropna())
    test_smiles = set(pd.read_csv(test_path)[SMILES_COL].dropna())

    overlap = train_smiles & test_smiles
    if overlap:
        raise ValueError(
            f"The stored split is corrupt: {len(overlap)} compound(s) appear "
            "in both the training and the test list."
        )

    return train_smiles, test_smiles


def partition_by_split(
    df: pd.DataFrame,
    split_dir: str = SPLIT_DIR,
    smiles_col: str = SMILES_COL
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits a dataframe into its training and test parts.

    Rows whose SMILES belongs to neither list are dropped and reported, which
    happens when the dataset changed after the split was created.
    """
    train_smiles, test_smiles = load_split(split_dir)

    df_train = df[df[smiles_col].isin(train_smiles)].copy()
    df_test = df[df[smiles_col].isin(test_smiles)].copy()

    unassigned = len(df) - len(df_train) - len(df_test)
    if unassigned > 0:
        log.warning(
            "%d compound(s) are in the dataset but not in the stored split. "
            "They were ignored. Recreate the split if the dataset changed.",
            unassigned
        )

    return df_train, df_test


def _sha256_or_none(path: str) -> str | None:
    """SHA-256 checksum of a file, or None when the file is absent."""
    if not os.path.isfile(path):
        return None

    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ======================================================================
# Section 3 -- CLI
# ======================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="ChemPyQSPR -- Create the canonical train / test split"
    )
    parser.add_argument("--input-csv", type=str, default=INPUT_CSV,
                        help=f"Featurized dataset. Default: {INPUT_CSV}")
    parser.add_argument("--split-dir", type=str, default=SPLIT_DIR,
                        help=f"Folder for the split files. Default: {SPLIT_DIR}")
    parser.add_argument("--test-size", type=float, default=TEST_SIZE,
                        help=f"Fraction held out for testing. Default: {TEST_SIZE}")
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE,
                        help=f"Seed of the split. Default: {RANDOM_STATE}")
    parser.add_argument("--force", action="store_true", default=False,
                        help="Overwrite an existing split.")
    return parser.parse_args()


def main():
    args = parse_args()

    train_path = os.path.join(args.split_dir, os.path.basename(TRAIN_SMILES_CSV))
    if os.path.exists(train_path) and not args.force:
        log.error("A split already exists at '%s'.", args.split_dir)
        log.error("Keep it, so that every experiment is comparable, or pass --force to replace it.")
        sys.exit(1)

    if not os.path.exists(args.input_csv):
        log.error("Input dataset '%s' not found. Run the featurization step first.", args.input_csv)
        sys.exit(1)

    log.info("=" * 75)
    log.info("ChemPyQSPR -- Creating the canonical train / test split")
    log.info("=" * 75)

    df = pd.read_csv(args.input_csv)
    train_smiles, test_smiles = make_split(
        df,
        test_size=args.test_size,
        random_state=args.random_state
    )

    save_split(
        train_smiles,
        test_smiles,
        split_dir=args.split_dir,
        source_csv=args.input_csv,
        test_size=args.test_size,
        random_state=args.random_state
    )

    log.info("-" * 75)
    log.info("Training compounds : %d", len(train_smiles))
    log.info("Test compounds     : %d (held out until the final evaluation)", len(test_smiles))
    log.info("=" * 75)


if __name__ == "__main__":
    main()
