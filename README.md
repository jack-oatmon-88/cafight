CAFIGHT v0.2
════════════════════════════════════════════════════════════════

FOLDER LAYOUT (create these if they don't exist):

  cafight\
  ├── layer1.py          ← engine (do not run directly)
  ├── layer2.py          ← run this
  ├── paths.py           ← folder config (edit if needed)
  ├── README.md
  │
  ├── cafight_data\      ← reference data
  │   ├── nsrdb\         ← PhysioNet NSRDB (already downloaded)
  │   └── fantasia\      ← PhysioNet Fantasia (if downloaded)
  │
  ├── subject_data\      ← DROP zone: put CSV/TXT files here
  │
  └── logs\              ← all output lands here automatically
      ├── cafight_baseline.pkl
      ├── cafight_baseline_report.png
      ├── cafight_<subject>_report.txt
      └── cafight_<subject>_dashboard.png

════════════════════════════════════════════════════════════════
SETUP (run once)
════════════════════════════════════════════════════════════════

  cd C:\Users\hp\OneDrive\documents\mycelia\cafight
  python -m venv cafight_data\hrv_env
  cafight_data\hrv_env\Scripts\activate
  pip install wfdb numpy scipy matplotlib antropy nolds

Activate the env each session:
  cafight_data\hrv_env\Scripts\activate

════════════════════════════════════════════════════════════════
CHAMBER A — BUILD REFERENCE  (run once, add more anytime)
════════════════════════════════════════════════════════════════

  python layer2.py --mode reference

  This reads cafight_data\nsrdb\ and cafight_data\fantasia\
  automatically. Outputs to logs\.

Add more subjects later:
  python layer2.py --mode reference --csv_dir ./more_healthy_data
  python layer2.py --mode reference --csv new_subject.csv --label "Subject 019"

Inspect current baseline:
  python layer2.py --mode reference --inspect

Show folder layout:
  python layer2.py --layout

════════════════════════════════════════════════════════════════
CHAMBER B — WATCH A SUBJECT
════════════════════════════════════════════════════════════════

Drop files (CSV or TXT) into subject_data\ then:
  python layer2.py --mode subject --scan

Single file:
  python layer2.py --mode subject --csv subject_data\patient.csv
  python layer2.py --mode subject --txt subject_data\rr_data.txt
  python layer2.py --mode subject --record cafight_data\nsrdb\19830

Named column:
  python layer2.py --mode subject --csv data.csv --column rr_ms

Limit beats:
  python layer2.py --mode subject --csv data.csv --n_beats 4000

════════════════════════════════════════════════════════════════
DATA FORMAT FOR SUBJECT FILES
════════════════════════════════════════════════════════════════

RR intervals in MILLISECONDS. Range 300–2000ms auto-filtered.

CSV — single column (no header):
  880.5
  854.2
  ...

CSV — with header:
  time,rr_ms,hr
  0.0,880.5,68
  ...
  → use --column rr_ms

TXT — one value per line:
  880.5
  854.2
  ...

Sources:
  Apple Watch    → Health Auto Export app → RR intervals CSV
  Garmin         → Connect IQ RR export
  Polar          → Polar Flow RR export
  Oura Ring      → API heartrate_variability
  Whoop          → data export CSV

════════════════════════════════════════════════════════════════
OUTPUT FILES  (all in logs\)
════════════════════════════════════════════════════════════════

  cafight_baseline.pkl            reference (persistent)
  cafight_baseline_report.png     reference dashboard
  cafight_<label>_report.txt      narrative text report
  cafight_<label>_dashboard.png   visual geometry dashboard

════════════════════════════════════════════════════════════════
NOT A MEDICAL DEVICE. NOT A DIAGNOSIS.
Clinical interpretation requires a physician.
════════════════════════════════════════════════════════════════
