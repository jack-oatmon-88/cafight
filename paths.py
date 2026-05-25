"""
CAFIGHT — Path Configuration
Edit this file to match your local setup.
Everything else reads from here.
"""

import os

# ── Root: the cafight folder ──────────────────────────────────
# This file lives in the same folder as layer1.py and layer2.py.
# ROOT is auto-detected as that folder.
ROOT = os.path.dirname(os.path.abspath(__file__))

# ── Chamber A: reference data ─────────────────────────────────
# Subfolders inside cafight_data are scanned automatically.
REFERENCE_DATA_DIR = os.path.join(ROOT, "cafight_data")

# Known reference dataset subfolders (auto-detected if present)
NSRDB_DIR    = os.path.join(REFERENCE_DATA_DIR, "nsrdb")
FANTASIA_DIR = os.path.join(REFERENCE_DATA_DIR, "fantasia")

# ── Chamber B: subject drop zone ──────────────────────────────
# Drop any CSV or TXT here. layer2 --mode subject --scan will
# pick up everything in this folder automatically.
SUBJECT_DATA_DIR = os.path.join(ROOT, "subject_data")

# ── Logs and outputs ──────────────────────────────────────────
LOGS_DIR = os.path.join(ROOT, "logs")

# Baseline file (persistent — Chamber A builds this, Chamber B reads it)
BASELINE_FILE = os.path.join(LOGS_DIR, "cafight_baseline.pkl")


def ensure_dirs():
    """Create required folders if they don't exist yet."""
    for d in [REFERENCE_DATA_DIR, SUBJECT_DATA_DIR, LOGS_DIR]:
        os.makedirs(d, exist_ok=True)


def log_path(filename: str) -> str:
    """Return full path for a log/output file."""
    ensure_dirs()
    return os.path.join(LOGS_DIR, filename)


def subject_files() -> list:
    """
    Return all CSV and TXT files in the subject drop zone.
    Used by: layer2 --mode subject --scan
    """
    if not os.path.isdir(SUBJECT_DATA_DIR):
        return []
    files = []
    for f in sorted(os.listdir(SUBJECT_DATA_DIR)):
        if f.lower().endswith(('.csv', '.txt')):
            files.append(os.path.join(SUBJECT_DATA_DIR, f))
    return files


def print_layout():
    print()
    print("  CAFIGHT folder layout")
    print("  ─────────────────────────────────────────────")
    items = [
        ("Root",          ROOT),
        ("Reference data",REFERENCE_DATA_DIR),
        ("  NSRDB",       NSRDB_DIR),
        ("  Fantasia",    FANTASIA_DIR),
        ("Subject drop",  SUBJECT_DATA_DIR),
        ("Logs / outputs",LOGS_DIR),
        ("Baseline file", BASELINE_FILE),
    ]
    for name, path in items:
        exists = "✓" if os.path.exists(path) else "·"
        print(f"  {exists}  {name:<18} {path}")
    print()
