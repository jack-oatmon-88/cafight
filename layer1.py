"""
CAFIGHT v0.2
════════════════════════════════════════════════════
LAYER 1  —  THE ENGINE
════════════════════════════════════════════════════
Pure geometry. No UI. No thresholds.
Imported by layer2.py. Never run directly.

Contains:
  - Data loaders (PhysioNet, CSV, TXT)
  - Geometry primitives (AMI, FNN, Hurst, SampEn, LF/HF)
  - Phase space reconstruction
  - Basin geometry (dist_z, recovery, intermittency)
  - Battery runner (one call → full geometry dict)
  - Baseline builder + loader + updater
"""

import os
import pickle
import warnings
import numpy as np
warnings.filterwarnings('ignore')


# ════════════════════════════════════════════════════
# DATA LOADERS
# ════════════════════════════════════════════════════

def load_rr_physionet(record_path: str,
                      ann_ext: str = 'atr') -> np.ndarray:
    """
    Load RR intervals from PhysioNet annotation file.
    Does NOT need the .dat file — only .hea and annotation file.

    record_path : path without extension
                  e.g.  ./nsrdb/16265
                        ./fantasia/f1o01
    ann_ext     : annotation extension
                  'atr' for NSRDB (default)
                  'ecg' for Fantasia
    """
    import wfdb
    ann = wfdb.rdann(record_path, ann_ext)
    hea = wfdb.rdheader(record_path)
    fs  = hea.fs
    normal_idx = [i for i, s in enumerate(ann.symbol) if s == 'N']
    rr = np.diff(ann.sample[normal_idx]) / fs * 1000.0
    return _filter_rr(rr)


def load_rr_csv(filepath: str, column: str = None,
                delimiter: str = ',') -> np.ndarray:
    """
    Load RR intervals from CSV file (values in milliseconds).

    Single-column file:
        300.0
        880.5
        ...

    Multi-column with header:
        time,rr_ms,hr
        0.0,880.5,68
        ...
        → use column='rr_ms'
    """
    import csv
    with open(filepath, 'r') as f:
        rows = list(csv.reader(f, delimiter=delimiter))
    if not rows:
        raise ValueError(f"Empty file: {filepath}")

    # Detect header
    try:
        float(rows[0][0])
        start   = 0
        col_idx = 0
    except ValueError:
        start   = 1
        headers = [h.strip().lower() for h in rows[0]]
        if column:
            col_idx = headers.index(column.lower())
        else:
            col_idx = 0

    vals = []
    for row in rows[start:]:
        try:
            vals.append(float(row[col_idx].strip()))
        except (ValueError, IndexError):
            continue
    return _filter_rr(np.array(vals))


def load_rr_txt(filepath: str) -> np.ndarray:
    """
    Load RR intervals from plain text file.
    One value per line, in milliseconds.
    """
    rr = np.loadtxt(filepath)
    if rr.ndim > 1:
        rr = rr[:, 0]
    return _filter_rr(rr)


def _filter_rr(rr: np.ndarray) -> np.ndarray:
    """Physiological range filter. 300–2000ms."""
    return rr[(rr > 300) & (rr < 2000)]


def load_rr(source: str, column: str = None) -> np.ndarray:
    """
    Universal loader. Detects format from extension.
        .hea or no extension  → PhysioNet
        .csv                  → CSV
        .txt                  → plain text
    """
    ext = os.path.splitext(source)[1].lower()
    if ext in ('', '.hea'):
        path = source.replace('.hea', '')
        return load_rr_physionet(path)
    elif ext == '.ecg':
        # Fantasia annotation file passed directly
        path = source.replace('.ecg', '')
        return load_rr_physionet(path, ann_ext='ecg')
    elif ext == '.csv':
        return load_rr_csv(source, column)
    elif ext == '.txt':
        return load_rr_txt(source)
    else:
        raise ValueError(f"Unknown file format: {ext}. Use .csv, .txt, or PhysioNet path.")


# ════════════════════════════════════════════════════
# GEOMETRY PRIMITIVES
# ════════════════════════════════════════════════════

def ami(rr: np.ndarray, max_lag: int = 60) -> tuple:
    """
    Average Mutual Information → τ (coherence time).
    τ = first local minimum. System discovers its own coherence time.
    Returns (tau, ami_curve)
    """
    from scipy.stats import entropy as sc_entropy
    n      = len(rr)
    n_bins = max(10, int(np.sqrt(n / 5)))
    curve  = np.zeros(max_lag)
    hist, _ = np.histogram(rr, bins=n_bins)
    hist    = hist / hist.sum()
    h_m     = sc_entropy(hist + 1e-12)
    for lag in range(max_lag):
        x = rr[:n-lag]; y = rr[lag:]
        j, _, _ = np.histogram2d(x, y, bins=n_bins)
        j = j / j.sum()
        curve[lag] = max(0, 2*h_m - sc_entropy(j.flatten() + 1e-12))
    tau = 1
    for i in range(1, max_lag-1):
        if curve[i] < curve[i-1] and curve[i] < curve[i+1]:
            tau = i; break
    return tau, curve


def fnn(rr: np.ndarray, tau: int,
        max_dim: int = 10, rtol: float = 15.0) -> tuple:
    """
    False Nearest Neighbors → D (embedding dimension).
    D = dimension where false neighbors drop below 5%.
    Returns (D, fnn_fractions)
    """
    n = len(rr); fracs = np.zeros(max_dim); Ra = np.std(rr)
    for dim in range(1, max_dim+1):
        n_pts = n - dim*tau
        if n_pts < 20: break
        states = np.array([rr[i:i+dim*tau:tau] for i in range(n_pts)])
        fc = tot = 0
        for i in range(0, n_pts, 5):
            d = np.linalg.norm(states - states[i], axis=1)
            d[i] = np.inf; nn = np.argmin(d); rd = d[nn]
            if rd < 1e-10: continue
            if i+dim*tau < n and nn+dim*tau < n:
                rd1 = abs(rr[i+dim*tau] - rr[nn+dim*tau])
                if np.sqrt(rd**2+rd1**2)/rd > rtol or rd1/Ra > 2.0:
                    fc += 1
                tot += 1
        fracs[dim-1] = fc / max(tot, 1)
    D = max_dim
    for i in range(max_dim):
        if fracs[i] < 0.05: D = i+1; break
    return D, fracs


def hurst(rr: np.ndarray) -> float:
    """
    Hurst exponent via DFA.
    Healthy: ~0.85–1.1 (persistent fractal memory).
    Degrading: toward 0.5 (random, memory lost).
    """
    try:
        import nolds
        return float(nolds.dfa(rr))
    except Exception:
        n = len(rr)
        scales = np.logspace(1, np.log10(max(n//4, 11)), 10).astype(int)
        rs_all = []
        for sc in scales:
            rsl = []
            for s in range(0, n-sc, sc):
                c = rr[s:s+sc]; p = np.cumsum(c - c.mean())
                rsl.append((p.max()-p.min()) / (c.std()+1e-12))
            if rsl: rs_all.append(np.mean(rsl))
        if len(rs_all) > 2:
            return float(np.clip(
                np.polyfit(np.log(scales[:len(rs_all)]),
                           np.log(rs_all), 1)[0], 0, 2))
        return 1.0


def sample_entropy(rr: np.ndarray) -> float:
    """
    Sample Entropy — complexity measure.
    Healthy: moderate complexity.
    Disease: often reduced (system becoming too regular).
    """
    try:
        import antropy
        return float(antropy.sample_entropy(rr, order=2))
    except Exception:
        return float('nan')


def lf_hf(rr: np.ndarray, fs: float = 4.0) -> dict:
    """
    Spectral decomposition: LF (0.04–0.15 Hz), HF (0.15–0.40 Hz).
    LF/HF ratio: autonomic balance.
    Elevated LF/HF = sympathetic dominance (stress response).
    """
    from scipy import signal as scsig
    t   = np.cumsum(rr) / 1000.0
    tu  = np.arange(t[0], t[-1], 1.0/fs)
    ri  = np.interp(tu, t, rr) - np.mean(np.interp(tu, t, rr))
    f, p = scsig.welch(ri, fs=fs, nperseg=min(256, len(ri)//2))
    trapz = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')
    lf_m = (f >= 0.04) & (f <= 0.15)
    hf_m = (f >= 0.15) & (f <= 0.40)
    lf = float(trapz(p[lf_m], f[lf_m])) if lf_m.sum() else 0.0
    hf = float(trapz(p[hf_m], f[hf_m])) if hf_m.sum() else 0.0
    return {"lf": lf, "hf": hf, "lf_hf": lf / (hf + 1e-12)}


def phase_space(rr: np.ndarray, tau: int, D: int) -> np.ndarray:
    """Build D-dimensional delay-embedded state vectors."""
    n = len(rr)
    return np.array([rr[i:i+D*tau:tau]
                     for i in range(n - (D-1)*tau)])


def basin_geometry(states: np.ndarray) -> dict:
    """
    Compute attractor geometry from phase-space states.
    Uses first 1/3 of series as internal baseline (or full if short).

    Returns dist_z, flow_angle, recovery_strength, intermittency.
    All continuous. No thresholds embedded.
    """
    n_base = max(10, len(states)//3)
    base   = states[:n_base]
    center = base.mean(axis=0)
    cov    = np.cov(base.T) if base.shape[1] > 1 else np.array([[np.var(base)]])
    if cov.ndim == 0: cov = np.array([[float(cov)]])
    try:   cov_inv = np.linalg.pinv(cov)
    except: cov_inv = np.eye(len(center))

    diffs  = states - center
    dr     = np.array([np.sqrt(max(0, d @ cov_inv @ d)) for d in diffs])
    dm, ds = dr[:n_base].mean(), dr[:n_base].std() + 1e-12
    dz     = (dr - dm) / ds

    vel  = np.diff(states, axis=0)
    tow  = center - states[:-1]
    nv   = np.linalg.norm(vel,  axis=1) + 1e-12
    nt   = np.linalg.norm(tow,  axis=1) + 1e-12
    fa   = np.sum(vel * tow, axis=1) / (nv * nt)
    w    = min(50, len(fa)//4)
    rec  = np.convolve(fa, np.ones(w)/w, mode='valid')
    intr = (np.abs(dz) > 2.0).astype(float)

    return {
        "dist_z":             dz,
        "flow_angle":         fa,
        "recovery_strength":  rec,
        "intermittency":      intr,
        "dist_z_late":        float(dz[len(dz)//2:].mean()),
        "recovery_late":      float(rec[len(rec)//2:].mean()),
        "intermittency_rate": float(intr.mean()),
    }


# ════════════════════════════════════════════════════
# FULL BATTERY
# ════════════════════════════════════════════════════

def run_battery(rr: np.ndarray, label: str,
                verbose: bool = True) -> dict:
    """
    Run the full CAFIGHT geometry battery on an RR series.

    Input : rr — numpy array of RR intervals in milliseconds
    Output: dict of all geometry readings

    No thresholds. No labels. Pure geometry.
    """
    if verbose:
        print(f"  [{label}] {len(rr):,} beats  "
              f"({len(rr)*rr.mean()/1000/60:.1f} min)", end="  ", flush=True)

    tau_, ami_  = ami(rr)
    D_,   fnn_  = fnn(rr, tau_)
    h_          = hurst(rr)
    se_         = sample_entropy(rr)
    sp_         = lf_hf(rr)
    rmssd_      = float(np.sqrt(np.mean(np.diff(rr)**2)))
    sdnn_       = float(np.std(rr))
    pnn50_      = float((np.abs(np.diff(rr)) > 50).mean())
    states_     = phase_space(rr, tau_, D_)
    basin_      = basin_geometry(states_)

    if verbose:
        print(f"τ={tau_}  D={D_}  H={h_:.3f}  RMSSD={rmssd_:.1f}ms")

    return {
        "label":            label,
        "n_beats":          len(rr),
        "mean_rr_ms":       float(rr.mean()),
        "tau":              tau_,
        "D":                D_,
        "ami_curve":        ami_,
        "fnn_fracs":        fnn_,
        "hurst":            h_,
        "sample_entropy":   se_,
        "rmssd_ms":         rmssd_,
        "sdnn_ms":          sdnn_,
        "pnn50":            pnn50_,
        "lf_ms2":           sp_["lf"],
        "hf_ms2":           sp_["hf"],
        "lf_hf_ratio":      sp_["lf_hf"],
        "dist_z":           basin_["dist_z"],
        "flow_angle":       basin_["flow_angle"],
        "recovery_strength":basin_["recovery_strength"],
        "intermittency":    basin_["intermittency"],
        "dist_z_late":      basin_["dist_z_late"],
        "recovery_late":    basin_["recovery_late"],
        "intermittency_rate":basin_["intermittency_rate"],
        "rr":               rr,
        "states":           states_,
    }


# ════════════════════════════════════════════════════
# BASELINE  —  persistent, accumulative, updatable
# ════════════════════════════════════════════════════

BASELINE_METRICS = [
    'tau', 'D', 'hurst', 'rmssd_ms', 'sdnn_ms',
    'pnn50', 'sample_entropy', 'lf_hf_ratio', 'mean_rr_ms'
]


def baseline_from_results(results: list) -> dict:
    """
    Build a baseline geometry from a list of battery results.
    Computes population statistics for each metric.
    """
    b = {
        "n_subjects":       len(results),
        "subject_labels":   [r["label"] for r in results],
        "subject_results":  results,
    }
    for m in BASELINE_METRICS:
        vals = [r[m] for r in results
                if not np.isnan(r.get(m, float('nan')))]
        if vals:
            b[f"{m}_mean"] = float(np.mean(vals))
            b[f"{m}_std"]  = float(np.std(vals))
            b[f"{m}_min"]  = float(np.min(vals))
            b[f"{m}_max"]  = float(np.max(vals))
            b[f"{m}_vals"] = vals

    # Population RR reference (up to 100k beats)
    all_rr = np.concatenate([r['rr'] for r in results])
    b["population_mean_rr"] = float(all_rr.mean())
    b["population_std_rr"]  = float(all_rr.std())
    b["population_rr_ref"]  = all_rr[:100000]

    # Normal ranges (mean ± 2σ)
    for m in BASELINE_METRICS:
        if f"{m}_mean" in b:
            b[f"{m}_range"] = (
                b[f"{m}_mean"] - 2*b[f"{m}_std"],
                b[f"{m}_mean"] + 2*b[f"{m}_std"]
            )
    return b


def save_baseline(baseline: dict, path: str):
    with open(path, 'wb') as f:
        pickle.dump(baseline, f)


def load_baseline(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Baseline not found: {path}\n"
            f"Run layer2.py --mode reference first.")
    with open(path, 'rb') as f:
        return pickle.load(f)


def update_baseline(baseline: dict, new_results: list,
                    path: str = None) -> dict:
    """
    Add new subjects to an existing baseline and recompute.
    Existing subjects are preserved.
    If path is given, saves updated baseline automatically.
    """
    existing = baseline.get("subject_results", [])
    existing_labels = {r["label"] for r in existing}

    added = 0
    for r in new_results:
        if r["label"] not in existing_labels:
            existing.append(r)
            added += 1
        else:
            print(f"  [skip] {r['label']} already in baseline")

    print(f"  Added {added} new subjects. "
          f"Total: {len(existing)} subjects.")

    new_baseline = baseline_from_results(existing)
    if path:
        save_baseline(new_baseline, path)
        print(f"  Baseline updated → {path}")
    return new_baseline


def zscore(value: float, metric: str, baseline: dict) -> float:
    mu = baseline.get(f"{metric}_mean")
    sd = baseline.get(f"{metric}_std")
    if mu is None or not sd:
        return float('nan')
    return (value - mu) / sd


def flag(z: float, low_is_bad: bool = True) -> str:
    """
    ✓  within 1σ
    △  1–2σ  (notable)
    ⚠  >2σ   (significant)
    """
    if np.isnan(z): return "?"
    if low_is_bad:
        if z < -2: return "⚠ LOW"
        if z < -1: return "△ LOW"
        if z >  2: return "△ HIGH"
        return "✓"
    else:
        if z >  2: return "⚠ HIGH"
        if z >  1: return "△ HIGH"
        if z < -2: return "△ LOW"
        return "✓"
