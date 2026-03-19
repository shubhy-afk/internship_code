"""
Data Loader — dataset-agnostic CSV loader for cache pre-warming.

To add a NEW dataset:
  1. Place the CSV file in the xell/ folder
  2. Add an entry to DATASET_REGISTRY below
"""

from __future__ import annotations
from typing import Any, Optional
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).parent


DATASET_REGISTRY = {

    "clinical": {
        "label":        "Clinical (Kaggle)",
        "file":         BASE_DIR / "c.csv",
        "query_col":    "clinical_notes",
        "response_template": lambda row: (
            f"Diagnosis: {row.get('diagnoses', 'N/A')}\n"
            f"Medications: {row.get('medications', 'N/A')}\n"
            f"Notes: {row.get('clinical_notes', '')}"
        ),
        "sample_queries": [
            "Patient with headache and shortness of breath",
            "Diabetic patient experiencing chest pain",
            "Elderly patient with back pain and nausea",
            "Patient complaining of dizziness and fever",
            "Chronic pain patient with fatigue",
        ],
    },

    "cybersecurity": {
        "label":        "Cybersecurity",
        "file":         BASE_DIR / "cybersecurity.csv",
        "query_col":    "alert_description",
        "response_template": lambda row: (
            f"Threat Type: {row.get('threat_type', 'N/A')}\n"
            f"Severity: {row.get('severity', 'N/A')}\n"
            f"Recommended Action: {row.get('recommended_action', 'N/A')}\n"
            f"Alert: {row.get('alert_description', '')}"
        ),
        "sample_queries": [
            "Suspicious login attempt from unknown IP",
            "Malware detected in email attachment",
            "Unusual outbound traffic on port 443",
        ],
    },
}


def list_available_datasets() -> dict[str, Any]:
    """Return {key: label} for all registered datasets whose CSV file exists."""
    return {
        key: cfg["label"]
        for key, cfg in DATASET_REGISTRY.items()
        if Path(cfg["file"]).exists()
    }


def load_dataset(dataset_key: str, max_rows: Optional[int] = None) -> pd.DataFrame:
    """Load a registered dataset by key."""
    cfg = DATASET_REGISTRY.get(dataset_key)
    if cfg is None:
        raise ValueError(f"Unknown dataset key: '{dataset_key}'.")
    if not Path(cfg["file"]).exists():
        raise FileNotFoundError(f"Dataset file not found: {cfg['file']}")
    df = pd.read_csv(cfg["file"])
    if max_rows:
        df = df.head(max_rows)
    return df


def build_query_response_pairs(
    df: pd.DataFrame,
    dataset_key: str = "clinical",
) -> list[tuple[str, str]]:
    """Convert dataset rows into (query, response) pairs for the cache."""
    cfg = DATASET_REGISTRY[dataset_key]
    query_col = cfg["query_col"]
    response_fn = cfg["response_template"]

    pairs = []
    for _, row in df.iterrows():
        query = str(row.get(query_col, "")).strip()
        if not query or query == "nan":
            continue
        response = response_fn(row)
        pairs.append((query, response))

    return pairs


def get_sample_queries(dataset_key: str = "clinical") -> list:
    """Return sample queries for the selected dataset."""
    cfg = DATASET_REGISTRY.get(dataset_key, {})
    return cfg.get("sample_queries", [])
