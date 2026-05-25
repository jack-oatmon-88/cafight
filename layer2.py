r"""
CAFIGHT v0.2
════════════════════════════════════════════════════════════════
LAYER 2  —  TWO CHAMBERS
════════════════════════════════════════════════════════════════

CHAMBER A — REFERENCE
    Builds, updates, and inspects the healthy attractor baseline.
    Data lives in:  cafight_data\
    Output goes to: logs\

CHAMBER B — SUBJECT
    Watches any individual RR series against the baseline.
    Drop files in:  subject_data\
    Output goes to: logs\

════════════════════════════════════════════════════════════════
USAGE
════════════════════════════════════════════════════════════════

── CHAMBER A: REFERENCE ────────────────────────────────────────

  Build from all known reference datasets:
    python layer2.py --mode reference

  Build from NSRDB only:
    python layer2.py --mode reference --nsrdb

  Build from Fantasia only:
    python layer2.py --mode reference --fantasia

  Add a single CSV to the reference:
    python layer2.py --mode reference --csv subject019.csv --label "Subject 019"

  Add a whole folder of CSVs:
    python layer2.py --mode reference --csv_dir ./extra_healthy

  Inspect current baseline:
    python layer2.py --mode reference --inspect

── CHAMBER B: SUBJECT ──────────────────────────────────────────

  Scan subject_data\\ folder and run all files found:
    python layer2.py --mode subject --scan

  Single file:
    python layer2.py --mode subject --csv subject_data\patient.csv --label "Patient 001"
    python layer2.py --mode subject --txt subject_data\rr_data.txt
    python layer2.py --mode subject --record cafight_data\nsrdb\19830

  Named column in CSV:
    python layer2.py --mode subject --csv data.csv --column rr_ms

  Limit beats:
    python layer2.py --mode subject --csv data.csv --n_beats 4000

  Show folder layout:
    python layer2.py --layout

════════════════════════════════════════════════════════════════
"""

import argparse
import os
import sys
import glob
import numpy as np
import warnings
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import layer1 as engine
import paths

# Fantasia record list
FANTASIA_RECORDS = [
    'f1o01','f1o02','f1o03','f1o04','f1o05',
    'f1o06','f1o07','f1o08','f1o09','f1o10',
    'f1y01','f1y02','f1y03','f1y04','f1y05',
    'f1y06','f1y07','f1y08','f1y09','f1y10',
    'f2o01','f2o02','f2o03','f2o04','f2o05',
    'f2o06','f2o07','f2o08','f2o09','f2o10',
    'f2y01','f2y02','f2y03','f2y04','f2y05',
    'f2y06','f2y07','f2y08','f2y09','f2y10',
]
FANTASIA_ANN_EXT = 'ecg'

NSRDB_RECORDS = [
    '16265','16272','16273','16420','16483','16539',
    '16773','16786','16795','17052','17453','18177',
    '18184','19088','19090','19093','19140','19830'
]

# ── Palette ───────────────────────────────────────────────────
BG    = "#0a0e14"; PANEL = "#111620"; BORDER = "#1e2535"
GREEN = "#3de8a0"; AMBER = "#f5c542"; RED    = "#e8445a"
BLUE  = "#4a9eff"; TEXT  = "#c8d8f0"; DIM    = "#506080"


def _ax(ax, title=""):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=DIM, labelsize=7)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
    if title:
        ax.set_title(title, color=TEXT, fontsize=8, pad=4,
                     loc='left', fontfamily='monospace')


# ════════════════════════════════════════════════════
# CHAMBER A  —  REFERENCE
# ════════════════════════════════════════════════════

def _load_physionet_folder(folder, record_list, n_beats,
                           existing_labels, tag="", ann_ext='atr'):
    """Load a set of PhysioNet records from a folder."""
    results = []
    for rec in record_list:
        label = f"{tag}{rec}" if tag else rec
        if label in existing_labels:
            print(f"  [skip] {label} already in baseline")
            continue
        hea = os.path.join(folder, rec + '.hea')
        ann = os.path.join(folder, rec + '.' + ann_ext)
        if not (os.path.exists(hea) and os.path.exists(ann)):
            continue
        try:
            rr = engine.load_rr_physionet(
                os.path.join(folder, rec), ann_ext=ann_ext)
            n  = n_beats if n_beats else len(rr)
            rr = rr[:n]
            if len(rr) < 500:
                print(f"  [skip] {label} — too few beats ({len(rr)})")
                continue
            results.append(engine.run_battery(rr, label))
        except Exception as e:
            print(f"  [err]  {label} — {e}")
    return results


def chamber_a(args):
    paths.ensure_dirs()
    baseline_path = paths.BASELINE_FILE
    new_results   = []

    # Load existing baseline
    if os.path.exists(baseline_path):
        print(f"Existing baseline: {baseline_path}")
        baseline = engine.load_baseline(baseline_path)
        print(f"  Currently: {baseline['n_subjects']} subjects")
        existing_labels = set(baseline.get("subject_labels", []))
    else:
        print(f"No baseline yet — will create: {baseline_path}")
        baseline        = None
        existing_labels = set()

    # ── NSRDB ─────────────────────────────────────────
    use_nsrdb = args.nsrdb or (not any([
        args.fantasia, args.csv, args.csv_dir, args.inspect]))
    if use_nsrdb and os.path.isdir(paths.NSRDB_DIR):
        print(f"\nNSRDB: {paths.NSRDB_DIR}")
        new_results += _load_physionet_folder(
            paths.NSRDB_DIR, NSRDB_RECORDS,
            args.n_beats, existing_labels)
    elif use_nsrdb:
        print(f"  NSRDB folder not found: {paths.NSRDB_DIR}")

    # ── Fantasia ──────────────────────────────────────
    use_fantasia = args.fantasia or (not any([
        args.nsrdb, args.csv, args.csv_dir, args.inspect]))
    if use_fantasia and os.path.isdir(paths.FANTASIA_DIR):
        print(f"\nFantasia: {paths.FANTASIA_DIR}")
        new_results += _load_physionet_folder(
            paths.FANTASIA_DIR, FANTASIA_RECORDS,
            args.n_beats, existing_labels,
            tag="ftasia_", ann_ext=FANTASIA_ANN_EXT)
    elif use_fantasia and not os.path.isdir(paths.FANTASIA_DIR):
        print(f"  Fantasia folder not found: {paths.FANTASIA_DIR}")

    # ── CSV folder ────────────────────────────────────
    if args.csv_dir:
        print(f"\nCSV folder: {args.csv_dir}")
        for path in sorted(glob.glob(
                os.path.join(args.csv_dir, '*.csv'))):
            label = os.path.splitext(os.path.basename(path))[0]
            if label in existing_labels:
                print(f"  [skip] {label}")
                continue
            try:
                rr = engine.load_rr_csv(path, args.column)
                n  = args.n_beats if args.n_beats else len(rr)
                if len(rr[:n]) < 500: continue
                new_results.append(engine.run_battery(rr[:n], label))
            except Exception as e:
                print(f"  [err]  {label} — {e}")

    # ── Single CSV ────────────────────────────────────
    if args.csv:
        label = args.label or os.path.splitext(
            os.path.basename(args.csv))[0]
        if label in existing_labels:
            print(f"  [skip] {label} already in baseline")
        else:
            try:
                rr = engine.load_rr_csv(args.csv, args.column)
                n  = args.n_beats if args.n_beats else len(rr)
                new_results.append(engine.run_battery(rr[:n], label))
            except Exception as e:
                print(f"  [err]  {label} — {e}")

    # ── Single TXT ────────────────────────────────────
    if args.txt:
        label = args.label or os.path.splitext(
            os.path.basename(args.txt))[0]
        if label not in existing_labels:
            try:
                rr = engine.load_rr_txt(args.txt)
                n  = args.n_beats if args.n_beats else len(rr)
                new_results.append(engine.run_battery(rr[:n], label))
            except Exception as e:
                print(f"  [err]  {label} — {e}")

    # ── Build / update ────────────────────────────────
    if not new_results and baseline is None:
        print("\nERROR: No data loaded and no existing baseline.")
        print(f"Check cafight_data folder: {paths.REFERENCE_DATA_DIR}")
        sys.exit(1)

    if new_results:
        if baseline is None:
            baseline = engine.baseline_from_results(new_results)
            engine.save_baseline(baseline, baseline_path)
            print(f"\nBaseline created: {len(new_results)} subjects")
        else:
            baseline = engine.update_baseline(
                baseline, new_results, baseline_path)
    else:
        print("\nNo new subjects added.")

    _print_baseline_summary(baseline)

    out_png = paths.log_path("cafight_baseline_report.png")
    _draw_reference_dashboard(baseline, out_png)
    print(f"\nBaseline  → {baseline_path}")
    print(f"Report    → {out_png}")


def chamber_a_inspect():
    baseline = engine.load_baseline(paths.BASELINE_FILE)
    _print_baseline_summary(baseline)
    out_png = paths.log_path("cafight_baseline_report.png")
    _draw_reference_dashboard(baseline, out_png)
    print(f"Report → {out_png}")


# ════════════════════════════════════════════════════
# CHAMBER B  —  SUBJECT
# ════════════════════════════════════════════════════

def chamber_b(args):
    paths.ensure_dirs()

    baseline = engine.load_baseline(paths.BASELINE_FILE)
    print(f"Baseline loaded: {baseline['n_subjects']} subjects\n")

    # Collect files to process
    to_run = []  # list of (rr_array, label)

    if args.scan:
        files = paths.subject_files()
        if not files:
            print(f"No CSV/TXT files found in: {paths.SUBJECT_DATA_DIR}")
            print("Drop files there and run again.")
            sys.exit(0)
        print(f"Scan mode: {len(files)} file(s) found in subject_data\\")
        for f in files:
            label = os.path.splitext(os.path.basename(f))[0]
            try:
                rr = engine.load_rr(f, args.column)
                n  = args.n_beats if args.n_beats else len(rr)
                to_run.append((rr[:n], label))
            except Exception as e:
                print(f"  [err] {label} — {e}")

    elif args.record:
        label = args.label or os.path.basename(args.record)
        # Auto-detect annotation extension from available files
        rec   = args.record.replace('\\', '/').replace('\\', '/')
        if os.path.exists(rec + '.ecg'):
            ann_ext = 'ecg'
        else:
            ann_ext = 'atr'
        rr    = engine.load_rr_physionet(args.record, ann_ext=ann_ext)
        n     = args.n_beats if args.n_beats else len(rr)
        to_run.append((rr[:n], label))

    elif args.csv:
        label = args.label or os.path.splitext(
            os.path.basename(args.csv))[0]
        rr    = engine.load_rr_csv(args.csv, args.column)
        n     = args.n_beats if args.n_beats else len(rr)
        to_run.append((rr[:n], label))

    elif args.txt:
        label = args.label or os.path.splitext(
            os.path.basename(args.txt))[0]
        rr    = engine.load_rr_txt(args.txt)
        n     = args.n_beats if args.n_beats else len(rr)
        to_run.append((rr[:n], label))

    else:
        print("ERROR: provide --scan, --record, --csv, or --txt")
        sys.exit(1)

    # Run each subject
    for rr, label in to_run:
        print(f"\n{'─'*55}")
        print(f"Subject: {label}")
        result = engine.run_battery(rr, label)
        z, cs  = _compute_zscores(result, baseline)
        result["z"] = z
        result["coherence_score"] = cs

        narrative  = _build_narrative(result, baseline, z, cs)
        print(narrative)

        safe  = label.replace(' ','_').replace('/','_').replace('\\','_')
        txt_p = paths.log_path(f"cafight_{safe}_report.txt")
        png_p = paths.log_path(f"cafight_{safe}_dashboard.png")

        with open(txt_p, 'w', encoding='utf-8') as f:
            f.write(narrative)
        _draw_subject_dashboard(result, baseline, z, cs, png_p)

        print(f"Text report → {txt_p}")
        print(f"Dashboard   → {png_p}")


# ════════════════════════════════════════════════════
# SCORING
# ════════════════════════════════════════════════════

METRIC_DIRECTION = {
    "tau":            "both",
    "hurst":          "low",
    "rmssd_ms":       "low",
    "sdnn_ms":        "low",
    "pnn50":          "low",
    "sample_entropy": "low",
    "lf_hf_ratio":    "high",
}


def _compute_zscores(result, baseline):
    z = {}
    for metric, direction in METRIC_DIRECTION.items():
        # Skip metrics not present in baseline (e.g. all-nan SampEn)
        if baseline.get(f"{metric}_mean") is None:
            z[metric] = {"z": float('nan'), "flag": "?"}
            continue
        zval = engine.zscore(result[metric], metric, baseline)
        z[metric] = {
            "z":    zval,
            "flag": engine.flag(zval, low_is_bad=(direction == "low")),
        }
    scores = []
    for metric, direction in METRIC_DIRECTION.items():
        zv = z[metric]["z"]
        if np.isnan(zv): continue
        if direction == "low":
            scores.append(max(0, min(100, 50 - zv*15)))
        elif direction == "high":
            scores.append(max(0, min(100, 50 + zv*(-15))))
        else:
            scores.append(max(0, min(100, 50 - abs(zv)*15)))
    cs = float(np.mean(scores)) if scores else 50.0
    return z, cs


# ════════════════════════════════════════════════════
# NARRATIVE
# ════════════════════════════════════════════════════

def _build_narrative(result, baseline, z, cs):
    label = result["label"]
    n     = result["n_beats"]
    dur   = n * result["mean_rr_ms"] / 1000 / 60
    b     = baseline

    L = []
    L.append("=" * 60)
    L.append(f"  CAFIGHT v0.2 — GEOMETRY READING")
    L.append(f"  Subject : {label}")
    L.append(f"  Data    : {n:,} beats  ({dur:.0f} min)")
    L.append(f"  Mean RR : {result['mean_rr_ms']:.0f} ms"
             f"  (ref: {b['population_mean_rr']:.0f} ms)")
    L.append("=" * 60)

    # 1. Self-calibration
    L.append("\n  1. SELF-CALIBRATION")
    L.append("  " + "─"*40)
    tau   = result["tau"]
    tmu   = b["tau_mean"]; tsd = b["tau_std"]
    L.append(f"  τ (coherence time) : {tau} beats"
             f"  [ref: {tmu:.0f}±{tsd:.0f}]  {z['tau']['flag']}")
    if tau < tmu - 2*tsd:
        L.append("    → Coherence time compressed. System forgetting"
                 " its own state faster than reference population.")
    elif tau > tmu + 2*tsd:
        L.append("    → Coherence time extended. System holding state"
                 " longer than reference.")
    else:
        L.append("    → Within reference range.")

    D    = result["D"]
    Dmu  = b["D_mean"]
    L.append(f"  D (embedding dim)  : {D}  [ref mean: {Dmu:.1f}]")
    if D <= 1:
        L.append("    → System collapsing to 1 dimension."
                 " Degrees of freedom significantly reduced.")
    elif D >= 5:
        L.append("    → High-dimensional attractor. Rich complexity.")
    else:
        L.append("    → Within reference range.")

    # 2. Fractal
    L.append("\n  2. FRACTAL STRUCTURE  (Sector 15)")
    L.append("  " + "─"*40)
    h    = result["hurst"]
    hmu  = b["hurst_mean"]; hsd = b["hurst_std"]
    hz   = z["hurst"]["z"]; hf  = z["hurst"]["flag"]
    L.append(f"  Hurst : {h:.3f}  [ref: {hmu:.3f}±{hsd:.3f}]"
             f"  {hf}  z={hz:+.2f}")
    if h < 0.75:
        L.append("    → Fractal memory significantly degraded."
                 " Scale-invariant structure weakening toward random (0.5).")
    elif hz < -1:
        L.append("    → Below reference range. Fractal structure weaker"
                 " than typical healthy pattern.")
    else:
        L.append("    → Fractal structure within reference range.")

    se   = result["sample_entropy"]
    semu = b.get("sample_entropy_mean")
    sesd = b.get("sample_entropy_std")
    sez  = z["sample_entropy"]["z"]
    sef  = z["sample_entropy"]["flag"]
    if not np.isnan(se) and semu is not None:
        L.append(f"  SampEn: {se:.3f}  [ref: {semu:.3f}±{sesd:.3f}]"
                 f"  {sef}  z={sez:+.2f}")
        if sez < -2:
            L.append("    → Entropy significantly reduced. System more"
                     " regular than reference. Reduced complexity.")
        elif sez < -1:
            L.append("    → Entropy below reference range.")
        else:
            L.append("    → Within reference range.")
    elif not np.isnan(se):
        L.append(f"  SampEn: {se:.3f}  [no reference — skipped]")

    # 3. Variability
    L.append("\n  3. VARIABILITY  (Sectors 6, 8, 20)")
    L.append("  " + "─"*40)
    for name, key, unit in [
        ("RMSSD", "rmssd_ms", "ms"),
        ("SDNN",  "sdnn_ms",  "ms"),
        ("pNN50", "pnn50",    ""),
    ]:
        v  = result[key]
        mu = b[f"{key}_mean"]; sd = b[f"{key}_std"]
        zv = z[key]["z"];      fl = z[key]["flag"]
        L.append(f"  {name:<8}: {v:8.3f}{unit}"
                 f"  [ref: {mu:.3f}±{sd:.3f}]  {fl}  z={zv:+.2f}")

    rz = z["rmssd_ms"]["z"]
    if rz < -2:
        L.append("\n    → RMSSD significantly below reference."
                 " Parasympathetic tone suppressed."
                 " Sustained sympathetic activation.")
    elif rz < -1:
        L.append("\n    → RMSSD below reference. Reduced short-term variability.")
    else:
        L.append("\n    → Variability within reference range.")

    # 4. Autonomic
    L.append("\n  4. AUTONOMIC BALANCE  (Sector 10)")
    L.append("  " + "─"*40)
    lf   = result["lf_hf_ratio"]
    lfmu = b["lf_hf_ratio_mean"]; lfsd = b["lf_hf_ratio_std"]
    lfz  = z["lf_hf_ratio"]["z"]; lff  = z["lf_hf_ratio"]["flag"]
    L.append(f"  LF/HF : {lf:.2f}  [ref: {lfmu:.2f}±{lfsd:.2f}]"
             f"  {lff}  z={lfz:+.2f}")
    L.append(f"  LF    : {result['lf_ms2']:.1f} ms²")
    L.append(f"  HF    : {result['hf_ms2']:.1f} ms²")
    if lfz > 2:
        L.append("    → LF/HF significantly elevated."
                 " Sympathetic dominance. System under sustained"
                 " regulatory burden.")
    elif lfz > 1:
        L.append("    → Mild sympathetic tilt.")
    else:
        L.append("    → Autonomic balance within reference range.")

    # 5. Basin
    L.append("\n  5. BASIN GEOMETRY")
    L.append("  " + "─"*40)
    dz   = result["dist_z_late"]
    rec  = result["recovery_late"]
    intr = result["intermittency_rate"]
    L.append(f"  dist_z (late)   : {dz:+.3f} σ")
    L.append(f"  recovery        : {rec:+.3f}")
    L.append(f"  intermittency   : {intr:.3f}")

    if abs(dz) > 2:
        L.append(f"    → {abs(dz):.1f}σ from attractor center."
                 " Significant basin departure.")
    elif abs(dz) > 1:
        L.append(f"    → {abs(dz):.1f}σ displacement. Notable.")
    else:
        L.append("    → Near attractor center.")

    if rec < 0:
        L.append("    → Recovery negative: system moving AWAY"
                 " from attractor. Basin escape behavior.")
    elif rec < 0.05:
        L.append("    → Recovery near zero: weak return dynamics.")
    else:
        L.append("    → Recovery positive: converging toward attractor.")

    if intr > 0.2:
        L.append(f"    → Intermittency {intr:.1%}:"
                 " system outside 2σ basin >20% of time.")
    elif intr > 0.1:
        L.append(f"    → Intermittency {intr:.1%}: occasional excursions.")

    # 6. Score
    L.append("\n  6. COHERENCE GEOMETRY SCORE")
    L.append("  " + "─"*40)
    filled = int(cs/100 * 38)
    bar    = "█"*filled + "░"*(38-filled)
    status = ("⚠ DEGRADED GEOMETRY"  if cs < 35 else
              "△ NOTABLE DEPARTURE"  if cs < 50 else
              "✓ COHERENT GEOMETRY")
    L.append(f"  {cs:.1f}/100  [{bar}]")
    L.append(f"  {status}")

    # Summary
    L.append("\n  SUMMARY")
    L.append("  " + "─"*40)
    n_warn = sum(1 for v in z.values() if '⚠' in v["flag"])
    n_note = sum(1 for v in z.values() if '△' in v["flag"])
    if n_warn == 0 and n_note == 0:
        L.append("  All geometry readings within reference range.")
    else:
        if n_warn:
            wm = [k for k, v in z.items() if '⚠' in v["flag"]]
            L.append(f"  {n_warn} significant: {', '.join(wm)}")
        if n_note:
            nm = [k for k, v in z.items() if '△' in v["flag"]]
            L.append(f"  {n_note} notable:     {', '.join(nm)}")

    L.append("")
    L.append("  ─────────────────────────────────────────────")
    L.append("  Geometry reading only. Not a diagnosis.")
    L.append("  Clinical interpretation requires a physician.")
    L.append("=" * 60)
    return "\n".join(L)


# ════════════════════════════════════════════════════
# REFERENCE DASHBOARD
# ════════════════════════════════════════════════════

def _print_baseline_summary(b):
    print("\n" + "═"*55)
    print("  CAFIGHT  —  REFERENCE BASELINE")
    print("═"*55)
    print(f"  Subjects : {b['n_subjects']}")
    labels_str = ', '.join(b['subject_labels'])
    # wrap at 50 chars
    words = labels_str.split(', ')
    line = "  Labels   : "
    for w in words:
        if len(line) + len(w) > 60:
            print(line.rstrip(', '))
            line = "             " + w + ", "
        else:
            line += w + ", "
    print(line.rstrip(', '))
    print(f"  Mean RR  : {b['population_mean_rr']:.0f} ms")
    print()
    rows = [
        ("τ  (beats)",   "tau"),
        ("D  (dims)",    "D"),
        ("Hurst",        "hurst"),
        ("RMSSD ms",     "rmssd_ms"),
        ("SDNN ms",      "sdnn_ms"),
        ("SampEn",       "sample_entropy"),
        ("LF/HF",        "lf_hf_ratio"),
    ]
    print(f"  {'Metric':<16} {'Mean':>8} {'Std':>8} "
          f"{'Min':>8} {'Max':>8}")
    print("  " + "─"*52)
    for name, key in rows:
        mu = b.get(f"{key}_mean", float('nan'))
        sd = b.get(f"{key}_std",  float('nan'))
        lo = b.get(f"{key}_min",  float('nan'))
        hi = b.get(f"{key}_max",  float('nan'))
        print(f"  {name:<16} {mu:>8.3f} {sd:>8.3f} "
              f"{lo:>8.3f} {hi:>8.3f}")
    print("═"*55)


def _draw_reference_dashboard(baseline, output_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    results = baseline["subject_results"]
    records = [r["label"] for r in results]

    fig = plt.figure(figsize=(20, 18), facecolor=BG)
    gs  = gridspec.GridSpec(3, 4, figure=fig,
                            top=0.95, bottom=0.04,
                            left=0.06, right=0.97,
                            hspace=0.55, wspace=0.35)

    fig.text(0.05, 0.975,
        "CAFIGHT v0.2 — REFERENCE BASELINE",
        color=TEXT, fontsize=13, family='monospace',
        fontweight='bold', va='top')
    fig.text(0.05, 0.968,
        f"{baseline['n_subjects']} subjects  ·  "
        f"μ RR={baseline['population_mean_rr']:.0f}ms  ·  "
        f"The healthy attractor. Chamber B measures distance from this.",
        color=DIM, fontsize=9, family='monospace', va='top')

    specs = [
        ("τ — coherence time", "tau"),
        ("Hurst — fractal memory", "hurst"),
        ("RMSSD ms — vagal tone", "rmssd_ms"),
        ("LF/HF — autonomic balance", "lf_hf_ratio"),
    ]
    for col, (title, key) in enumerate(specs):
        ax = fig.add_subplot(gs[0, col])
        _ax(ax, title)
        vals   = [r[key] for r in results]
        mu, sd = np.mean(vals), np.std(vals)
        colors = [AMBER if abs(v-mu) > 2*sd else GREEN for v in vals]
        ax.bar(range(len(records)), vals, color=colors, alpha=0.85, width=0.6)
        ax.axhline(mu, color=TEXT, lw=1, ls='--', alpha=0.6)
        ax.fill_between([-0.5, len(records)-0.5],
                        mu-sd, mu+sd, color=TEXT, alpha=0.06)
        ax.set_xticks(range(len(records)))
        ax.set_xticklabels(records, rotation=45, ha='right', fontsize=5)
        ax.text(0.98, 0.95, f"μ={mu:.2f} ±{sd:.2f}",
                transform=ax.transAxes, ha='right', va='top',
                color=TEXT, fontsize=6.5, family='monospace')

    # Scatter
    ax_sc = fig.add_subplot(gs[1, 0:2])
    _ax(ax_sc, "Population geometry: RMSSD vs Hurst")
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    lfhfs = [r['lf_hf_ratio'] for r in results]
    norm  = Normalize(vmin=min(lfhfs), vmax=max(lfhfs))
    cmap  = plt.cm.RdYlGn_r
    for r in results:
        ax_sc.scatter(r['rmssd_ms'], r['hurst'],
                      s=r['tau']*4,
                      color=cmap(norm(r['lf_hf_ratio'])),
                      alpha=0.85, zorder=5)
        ax_sc.annotate(r['label'], (r['rmssd_ms'], r['hurst']),
                       fontsize=4.5, color=DIM, family='monospace',
                       xytext=(3,3), textcoords='offset points')
    ax_sc.set_xlabel("RMSSD (ms)", color=DIM, fontsize=8)
    ax_sc.set_ylabel("Hurst", color=DIM, fontsize=8)
    plt.colorbar(ScalarMappable(cmap=cmap, norm=norm),
                 ax=ax_sc).set_label("LF/HF", color=TEXT, fontsize=7)

    # AMI overlay
    ax_ami = fig.add_subplot(gs[1, 2:])
    _ax(ax_ami, "AMI curves — all subjects")
    for r in results:
        ax_ami.plot(np.arange(len(r['ami_curve'])), r['ami_curve'],
                    color=BLUE, lw=0.6, alpha=0.3)
        ax_ami.axvline(r['tau'], color=GREEN, lw=0.4, alpha=0.2)
    ax_ami.set_xlabel("lag (beats)", color=DIM, fontsize=7)
    ax_ami.set_ylabel("AMI", color=DIM, fontsize=7)

    # Histograms
    h_specs = [
        ("τ",      "tau",          GREEN),
        ("Hurst",  "hurst",        BLUE),
        ("RMSSD",  "rmssd_ms",     GREEN),
        ("SampEn", "sample_entropy", AMBER),
    ]
    for col, (title, key, col_c) in enumerate(h_specs):
        ax = fig.add_subplot(gs[2, col])
        _ax(ax, f"{title} distribution")
        vals = [r[key] for r in results
                if not np.isnan(r.get(key, float('nan')))]
        if len(vals) < 2:
            ax.text(0.5, 0.5, 'no data', transform=ax.transAxes,
                    ha='center', va='center', color=DIM,
                    fontsize=8, family='monospace')
            continue
        mu, sd = np.mean(vals), np.std(vals)
        ax.hist(vals, bins=max(1, min(8, len(vals))),
                color=col_c, alpha=0.75, edgecolor=BORDER)
        ax.axvline(mu,    color=TEXT, lw=1.5, ls='--')
        ax.axvline(mu+sd, color=DIM,  lw=0.8, ls=':')
        ax.axvline(mu-sd, color=DIM,  lw=0.8, ls=':')
        ax.text(0.98, 0.95, f"μ={mu:.2f} σ={sd:.2f}",
                transform=ax.transAxes, ha='right', va='top',
                color=TEXT, fontsize=6.5, family='monospace')

    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor=BG, edgecolor='none')
    print(f"  Chart → {output_path}")


# ════════════════════════════════════════════════════
# SUBJECT DASHBOARD
# ════════════════════════════════════════════════════

def _draw_subject_dashboard(result, baseline, z, cs, output_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.patches import FancyBboxPatch

    color_main = RED if cs < 35 else AMBER if cs < 55 else GREEN
    label = result["label"]
    b     = baseline

    fig = plt.figure(figsize=(20, 26), facecolor=BG)
    gs  = gridspec.GridSpec(5, 4, figure=fig,
                            top=0.955, bottom=0.03,
                            left=0.06, right=0.97,
                            hspace=0.50, wspace=0.35)

    fig.text(0.05, 0.978,
        f"CAFIGHT v0.2 — {label}",
        color=TEXT, fontsize=13, family='monospace',
        fontweight='bold', va='top')
    fig.text(0.05, 0.971,
        f"{result['n_beats']:,} beats  ·  "
        f"{result['n_beats']*result['mean_rr_ms']/1000/60:.0f} min  ·  "
        f"Mean RR={result['mean_rr_ms']:.0f}ms  ·  "
        f"Coherence: {cs:.1f}/100",
        color=color_main, fontsize=9, family='monospace', va='top')
    fig.text(0.05, 0.964,
        f"vs {b['n_subjects']}-subject healthy reference  ·  "
        "Geometry only. Not a diagnosis.",
        color=BORDER, fontsize=8, family='monospace', va='top')

    # Row 0: Z-score bars
    ax_z = fig.add_subplot(gs[0, :])
    _ax(ax_z, "Z-scores vs reference  (0=mean · ±1σ · ±2σ)")
    metrics_z = [("τ","tau"),("Hurst","hurst"),("RMSSD","rmssd_ms"),
                 ("SDNN","sdnn_ms"),("pNN50","pnn50"),
                 ("SampEn","sample_entropy"),("LF/HF","lf_hf_ratio")]
    lz  = [m[0] for m in metrics_z]
    zvs = [z[m[1]]["z"] for m in metrics_z]
    fls = [z[m[1]]["flag"] for m in metrics_z]
    cx  = np.arange(len(lz))
    bc  = [RED if abs(v)>2 else AMBER if abs(v)>1 else GREEN for v in zvs]
    ax_z.bar(cx, zvs, color=bc, alpha=0.85, width=0.5)
    for yv, col, ls in [(0,TEXT,'-'),(2,RED,'--'),(-2,RED,'--'),
                        (1,AMBER,':'),(  -1,AMBER,':')]:
        ax_z.axhline(yv, color=col, lw=0.8 if yv else 1,
                     ls=ls, alpha=0.5)
    ax_z.set_xticks(cx)
    ax_z.set_xticklabels(lz, color=TEXT, fontsize=9)
    ax_z.set_ylabel("σ from reference", color=DIM, fontsize=8)
    for i, (zv, fl) in enumerate(zip(zvs, fls)):
        if '⚠' in fl or '△' in fl:
            ax_z.text(i, zv + (0.1 if zv >= 0 else -0.25),
                      fl, ha='center', va='bottom',
                      color=RED if '⚠' in fl else AMBER,
                      fontsize=7.5, family='monospace')

    # Row 1: AMI, FNN, RR series
    ax_ami = fig.add_subplot(gs[1, 0])
    _ax(ax_ami, f"AMI → τ={result['tau']}")
    ami_c = result["ami_curve"]
    ax_ami.plot(np.arange(len(ami_c)), ami_c, color=BLUE, lw=1.2)
    ax_ami.axvline(result["tau"], color=GREEN, lw=1.5, ls='--')
    lo, hi = b["tau_range"]
    ax_ami.axvspan(max(0,lo), hi, color=GREEN, alpha=0.07)
    ax_ami.set_xlabel("lag", color=DIM, fontsize=7)

    ax_fnn = fig.add_subplot(gs[1, 1])
    _ax(ax_fnn, f"FNN → D={result['D']}")
    fnn_f = result["fnn_fracs"]
    ax_fnn.bar(np.arange(1, len(fnn_f)+1), fnn_f,
               color=BLUE, alpha=0.7, width=0.6)
    ax_fnn.axvline(result["D"],  color=GREEN, lw=1.5, ls='--')
    ax_fnn.axhline(0.05,         color=AMBER, lw=0.8, ls=':')
    ax_fnn.set_xlabel("dimension", color=DIM, fontsize=7)

    ax_rr = fig.add_subplot(gs[1, 2:])
    _ax(ax_rr, "RR series")
    rr = result["rr"]
    ax_rr.plot(np.arange(len(rr)), rr,
               color=color_main, lw=0.4, alpha=0.4)
    w = 100
    roll = np.convolve(rr, np.ones(w)/w, mode='valid')
    ax_rr.plot(np.arange(w//2, w//2+len(roll)), roll,
               color=color_main, lw=1.8)
    ax_rr.axhspan(b["population_mean_rr"]-b["population_std_rr"],
                  b["population_mean_rr"]+b["population_std_rr"],
                  color=GREEN, alpha=0.07, label="ref ±1σ")
    ax_rr.legend(fontsize=6, labelcolor=TEXT,
                 facecolor=PANEL, edgecolor=BORDER)
    ax_rr.set_xlabel("beat", color=DIM, fontsize=7)
    ax_rr.set_ylabel("RR ms", color=DIM, fontsize=7)

    # Row 2: dist_z, recovery
    ax_dz = fig.add_subplot(gs[2, 0:2])
    _ax(ax_dz, "dist_z — thermometer")
    dz = result["dist_z"]
    t  = np.arange(len(dz))
    ax_dz.fill_between(t, dz, 0, where=dz>0, color=RED,   alpha=0.2)
    ax_dz.fill_between(t, dz, 0, where=dz<0, color=GREEN, alpha=0.15)
    ax_dz.plot(t, dz, color=color_main, lw=0.8)
    for yv in [0, 2, -2]:
        ax_dz.axhline(yv, color=BORDER if yv==0 else RED,
                      lw=0.8, ls='-' if yv==0 else '--', alpha=0.5)
    ax_dz.text(0.98, 0.95, f"late={result['dist_z_late']:+.2f}σ",
               transform=ax_dz.transAxes, ha='right', va='top',
               color=TEXT, fontsize=7, family='monospace')
    ax_dz.set_xlabel("beat", color=DIM, fontsize=7)
    ax_dz.set_ylabel("σ", color=DIM, fontsize=7)

    ax_rs = fig.add_subplot(gs[2, 2:])
    _ax(ax_rs, "recovery_strength")
    rs = result["recovery_strength"]
    t  = np.arange(len(rs))
    ax_rs.fill_between(t, rs, 0, where=rs>0, color=GREEN, alpha=0.2)
    ax_rs.fill_between(t, rs, 0, where=rs<0, color=RED,   alpha=0.2)
    ax_rs.plot(t, rs, color=color_main, lw=0.9)
    ax_rs.axhline(0, color=BORDER, lw=0.8)
    ax_rs.text(0.98, 0.05, f"late={result['recovery_late']:+.3f}",
               transform=ax_rs.transAxes, ha='right', va='bottom',
               color=TEXT, fontsize=7, family='monospace')
    ax_rs.set_xlabel("beat", color=DIM, fontsize=7)

    # Row 3: phase portrait, radar
    ax_ph = fig.add_subplot(gs[3, 0:2])
    _ax(ax_ph, "Phase portrait (dims 1,2)")
    states = result["states"]
    if states.shape[1] >= 2:
        dz_n = (dz[:len(states)] - dz.min()) / \
               (dz.max()-dz.min()+1e-12)
        ax_ph.scatter(states[:,0], states[:,1],
                      c=dz_n[:len(states)],
                      cmap=plt.cm.RdYlGn_r, s=0.5, alpha=0.4)
    ax_ph.set_xlabel("RR(t)",   color=DIM, fontsize=7)
    ax_ph.set_ylabel("RR(t-τ)", color=DIM, fontsize=7)

    ax_rad = fig.add_subplot(gs[3, 2:], polar=True)
    faces  = ["Hurst","RMSSD","SDNN","pNN50","SampEn","recovery"]
    keys_r = ["hurst","rmssd_ms","sdnn_ms","pnn50",
              "sample_entropy","recovery_late"]
    angles = np.linspace(0, 2*np.pi, len(faces), endpoint=False).tolist()
    angles+= angles[:1]
    def nv(k):
        mu = b.get(f"{k}_mean", 1)
        return float(np.clip(result.get(k,0)/(mu+1e-12), 0, 1.5))
    vals_r = [nv(k) for k in keys_r] + [nv(keys_r[0])]
    ax_rad.set_facecolor(PANEL)
    ax_rad.set_theta_offset(np.pi/2)
    ax_rad.set_theta_direction(-1)
    ax_rad.set_thetagrids(np.degrees(angles[:-1]), faces,
                          color=DIM, fontsize=7)
    ax_rad.set_ylim(0, 1.4)
    ax_rad.plot(angles, vals_r, color=color_main, lw=2)
    ax_rad.fill(angles, vals_r, color=color_main, alpha=0.15)
    ax_rad.plot(angles, [1.0]*len(angles),
                color=GREEN, lw=1, ls='--', alpha=0.5)
    ax_rad.set_title("vs reference (dashed=1.0×)",
                     color=TEXT, fontsize=8, pad=14, loc='left',
                     fontfamily='monospace')
    ax_rad.grid(color=BORDER, lw=0.5)

    # Row 4: score bar + table
    ax_card = fig.add_subplot(gs[4, :])
    ax_card.set_facecolor(PANEL)
    ax_card.axis('off')
    bx = 0.03; by = 0.72; bw = 0.50; bh = 0.14
    ax_card.add_patch(FancyBboxPatch(
        (bx,by), bw, bh, boxstyle="round,pad=0.01",
        facecolor=BORDER, edgecolor='none',
        transform=ax_card.transAxes, zorder=2))
    ax_card.add_patch(FancyBboxPatch(
        (bx,by), bw*cs/100, bh, boxstyle="round,pad=0.01",
        facecolor=color_main, edgecolor='none', alpha=0.85,
        transform=ax_card.transAxes, zorder=3))
    ax_card.text(bx+bw/2, by+bh/2,
                 f"COHERENCE SCORE: {cs:.1f}/100",
                 ha='center', va='center', color=BG,
                 fontsize=11, fontfamily='monospace',
                 fontweight='bold', transform=ax_card.transAxes, zorder=4)

    tbl_rows = [
        ["τ",      f"{result['tau']}",
         f"{b['tau_mean']:.0f}±{b['tau_std']:.0f}",
         f"{z['tau']['z']:+.2f}", z['tau']['flag']],
        ["Hurst",  f"{result['hurst']:.3f}",
         f"{b['hurst_mean']:.3f}±{b['hurst_std']:.3f}",
         f"{z['hurst']['z']:+.2f}", z['hurst']['flag']],
        ["RMSSD",  f"{result['rmssd_ms']:.1f}ms",
         f"{b['rmssd_ms_mean']:.1f}±{b['rmssd_ms_std']:.1f}",
         f"{z['rmssd_ms']['z']:+.2f}", z['rmssd_ms']['flag']],
        ["SampEn", f"{result['sample_entropy']:.3f}" if not np.isnan(result['sample_entropy']) else "nan",
         f"{b['sample_entropy_mean']:.3f}±{b['sample_entropy_std']:.3f}" if b.get('sample_entropy_mean') else "no ref",
         f"{z['sample_entropy']['z']:+.2f}" if not np.isnan(z['sample_entropy']['z']) else "—",
         z['sample_entropy']['flag']],
        ["LF/HF",  f"{result['lf_hf_ratio']:.2f}",
         f"{b['lf_hf_ratio_mean']:.2f}±{b['lf_hf_ratio_std']:.2f}",
         f"{z['lf_hf_ratio']['z']:+.2f}", z['lf_hf_ratio']['flag']],
        ["dist_z", f"{result['dist_z_late']:+.3f}σ",
         "attractor dist","—",
         "⚠" if abs(result['dist_z_late'])>2 else
         "△" if abs(result['dist_z_late'])>1 else "✓"],
        ["recovery",f"{result['recovery_late']:+.3f}",
         "→ attractor","—",
         "⚠" if result['recovery_late']<0 else "✓"],
        ["intermit",f"{result['intermittency_rate']:.3f}",
         "outside 2σ","—",
         "⚠" if result['intermittency_rate']>0.2 else
         "△" if result['intermittency_rate']>0.1 else "✓"],
    ]
    tbl = ax_card.table(
        cellText=tbl_rows,
        colLabels=["Metric","Value","Reference","z","Flag"],
        cellLoc='center', loc='lower right',
        bbox=[0.52, 0.0, 0.48, 0.95])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.5)
    for (r_, c_), cell in tbl.get_celld().items():
        cell.set_facecolor(PANEL); cell.set_edgecolor(BORDER)
        fl_col = tbl_rows[r_-1][4] if r_>0 and c_==4 else None
        if r_ == 0:
            cell.set_text_props(color=TEXT, fontfamily='monospace',
                                fontweight='bold')
        elif fl_col and '⚠' in fl_col:
            cell.set_text_props(color=RED,   fontfamily='monospace')
        elif fl_col and '△' in fl_col:
            cell.set_text_props(color=AMBER, fontfamily='monospace')
        else:
            cell.set_text_props(color=TEXT,  fontfamily='monospace')
    tbl.scale(1, 1.35)

    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor=BG, edgecolor='none')
    print(f"  Chart → {output_path}")


# ════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="CAFIGHT v0.2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)

    parser.add_argument('--mode',
        choices=['reference','subject'],
        help='"reference" = Chamber A  |  "subject" = Chamber B')
    parser.add_argument('--layout', action='store_true',
        help='Show folder layout and exit')

    # Chamber A flags
    parser.add_argument('--nsrdb',    action='store_true',
        help='(A) Load NSRDB from cafight_data/nsrdb')
    parser.add_argument('--fantasia', action='store_true',
        help='(A) Load Fantasia from cafight_data/fantasia')
    parser.add_argument('--csv_dir',  default=None,
        help='(A) Folder of CSV reference subjects')
    parser.add_argument('--inspect',  action='store_true',
        help='(A) Inspect current baseline')

    # Chamber B flags
    parser.add_argument('--scan',     action='store_true',
        help='(B) Scan subject_data\\ folder and run all files')
    parser.add_argument('--record',   default=None,
        help='PhysioNet record path (no extension)')

    # Shared
    parser.add_argument('--csv',      default=None)
    parser.add_argument('--txt',      default=None)
    parser.add_argument('--column',   default=None,
        help='Column name in CSV')
    parser.add_argument('--label',    default=None,
        help='Subject label')
    parser.add_argument('--n_beats',  type=int, default=0,
        help='Max beats to use (0 = all)')

    args = parser.parse_args()

    if args.layout:
        paths.print_layout()
        return

    if not args.mode:
        parser.print_help()
        return

    paths.ensure_dirs()
    print()
    print("CAFIGHT v0.2")
    print(f"Mode    : {args.mode.upper()}")
    print(f"Baseline: {paths.BASELINE_FILE}")
    print()

    if args.mode == 'reference':
        if args.inspect:
            chamber_a_inspect()
        else:
            chamber_a(args)
    else:
        chamber_b(args)


if __name__ == "__main__":
    main()
