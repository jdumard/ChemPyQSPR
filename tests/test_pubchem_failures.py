"""
test_pubchem_failures.py
========================
Verifies that PubChem collection failures interrupt the pipeline instead of
producing a silently incomplete dataset.
"""

from pathlib import Path
import json
import sys
import urllib.error

import pandas as pd
import pytest

# Import the collection module
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import collect_flash_points as collector


class FakeResponse:
    """Minimal stand-in for the object returned by urllib.request.urlopen."""

    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        return False


def annotation_page(total_pages: int = 1, cid: int = 702) -> dict:
    """Builds a PubChem annotation payload with a single flash point record."""
    return {
        "Annotations": {
            "TotalPages": total_pages,
            "Annotation": [
                {
                    "LinkedRecords": {"CID": [cid]},
                    "Data": [
                        {"Value": {"Number": [13.0], "Unit": "C"}}
                    ]
                }
            ]
        }
    }


def is_property_request(request) -> bool:
    """A property lookup is the POST request carrying the CID payload."""
    return getattr(request, "data", None) is not None


def test_first_page_failure_interrupts_collection(monkeypatch):
    """A failure on the very first annotation page must stop the collection."""

    def always_fails(request, timeout=30):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(collector.urllib.request, "urlopen", always_fails)

    with pytest.raises(RuntimeError, match="page 1"):
        collector.get_pubchem_records()


def test_later_page_failure_interrupts_collection(monkeypatch):
    """A failure on page 2 of 2 must stop the collection, not skip the page."""
    calls = {"count": 0}

    def fails_on_second_page(request, timeout=30):
        calls["count"] += 1
        if calls["count"] == 1:
            return FakeResponse(annotation_page(total_pages=2))
        raise urllib.error.URLError("timeout")

    monkeypatch.setattr(collector.urllib.request, "urlopen", fails_on_second_page)

    with pytest.raises(RuntimeError, match="page 2 of 2"):
        collector.get_pubchem_records()


def test_property_batch_failure_interrupts_collection(monkeypatch):
    """A failure in the molecular property lookup must stop the collection."""

    def fails_on_property_lookup(request, timeout=30):
        if is_property_request(request):
            raise urllib.error.URLError("service unavailable")
        return FakeResponse(annotation_page(total_pages=1))

    monkeypatch.setattr(collector.urllib.request, "urlopen", fails_on_property_lookup)

    with pytest.raises(RuntimeError, match="batch 1 of 1"):
        collector.get_pubchem_records()


def test_empty_property_response_interrupts_collection(monkeypatch):
    """A formally valid but empty property response must stop the collection."""

    def returns_empty_properties(request, timeout=30):
        if is_property_request(request):
            return FakeResponse({"PropertyTable": {"Properties": []}})
        return FakeResponse(annotation_page(total_pages=1))

    monkeypatch.setattr(collector.urllib.request, "urlopen", returns_empty_properties)

    with pytest.raises(RuntimeError, match="no molecular properties"):
        collector.get_pubchem_records()


def test_interrupted_collection_preserves_existing_datasets(monkeypatch, tmp_path):
    """When collection is interrupted, previously saved datasets stay untouched."""
    records_csv = tmp_path / "records.csv"
    output_csv = tmp_path / "flash_point_database.csv"
    manifest_json = tmp_path / "collection_manifest.json"

    previous_records = "name,smiles,flash_point\nethanol,CCO,13.0\n"
    previous_output = "name,smiles,flash_point\nethanol,CCO,13.0\n"
    previous_manifest = '{"schema_version": 1}'

    records_csv.write_text(previous_records, encoding="utf-8")
    output_csv.write_text(previous_output, encoding="utf-8")
    manifest_json.write_text(previous_manifest, encoding="utf-8")

    monkeypatch.setattr(collector, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(collector, "RECORDS_CSV", str(records_csv))
    monkeypatch.setattr(collector, "OUTPUT_CSV", str(output_csv))
    monkeypatch.setattr(collector, "MANIFEST_JSON", str(manifest_json))

    # The CHEMINFO source succeeds; only PubChem fails.
    monkeypatch.setattr(
        collector,
        "get_molecule_features_records",
        lambda: [{
            "name": "acetone",
            "smiles": "CC(C)=O",
            "flash_point": -20.0,
            "source_dataset": "CHEMINFO",
            "source_record_id": "row_0",
            "source_reference": "lab_A"
        }]
    )

    def always_fails(request, timeout=30):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(collector.urllib.request, "urlopen", always_fails)

    with pytest.raises(RuntimeError):
        collector.main()

    # Nothing was overwritten by a partial collection.
    assert records_csv.read_text(encoding="utf-8") == previous_records
    assert output_csv.read_text(encoding="utf-8") == previous_output
    assert manifest_json.read_text(encoding="utf-8") == previous_manifest

    # And the preserved files are still readable as the previous datasets.
    assert len(pd.read_csv(output_csv)) == 1
    assert json.loads(manifest_json.read_text(encoding="utf-8"))["schema_version"] == 1
