"""Brain age by normative inversion on a table of ROI measures (e.g. AHEAD volumes) and chronological age.

Input: a CSV/TSV file (comma, semicolon or tab separated; Excel: "Save as CSV"), one row per subject, with an age
column and one column per ROI measure. Optionally an ID column, a group column (controls vs patients) and an
intracranial-volume (ICV) column.

What it does
------------
1. Controls with a known age are the training set. Patients (``--group-col`` / ``--train-groups``) and subjects
   without an age are never used for training.
2. With --exclude-outliers, fit a preliminary normative model on ALL eligible controls once and exclude subjects
   with at least --outlier-min-rois marginal residuals beyond --outlier-z. Freeze this subset BEFORE splitting.
3. Cross-validation over retained controls only. Preprocessing and predictive models are refitted on each training
   fold. Held-out retained controls receive one out-of-fold estimate each. Because global QC uses their true ages,
   performance is conditional on this selection, not an independent estimate on unselected controls.
4. A final model fitted on all retained controls estimates age for other originally eligible application subjects
   (patients, missing age). Excluded controls never enter predictions.
5. For comparison, ridge regression of age on the same features (penalty by leave-one-out), raw and with the usual
   linear age-bias correction fitted on training data only.

Per subject the output has the estimate (maximum likelihood, flat prior on age), its SE, the posterior SD, the 95%
highest-density interval (two pieces when the likelihood has two peaks) and the brain-age gap.

Usage (from the brainage folder)
--------------------------------
    python run_brain_age.py ahead.csv --age-col Age --id-col Subject
    python run_brain_age.py ahead.csv --age-col Age --features "vol_*" --icv-col ICV --log
    python run_brain_age.py all.csv --age-col Age --group-col Diagnosis --train-groups HC --df auto

``--features`` takes a comma-separated list of column names, wildcards allowed ("vol_*,*_thickness"). Without it all
numeric columns except the ID, age, group and ICV columns are used.

Outputs in ``--out`` (default ``results/run_<table name>``):
    predictions.csv       one row per subject (out-of-fold for controls, final model for the others)
    summary.txt           performance of the controls' out-of-fold estimates, NI vs ridge, plus the settings
    pred_vs_true.svg      predicted against true age, normative inversion and ridge
    normative_curves.svg  per ROI: data, fitted mean curve and 95% band of the final model (check the fit here)
    df_selection.csv      only with --df auto: held-out log-likelihood per spline df
    qc_final.csv          global pre-CV QC scores and retention (with --exclude-outliers)
    excluded_subjects.csv global exclusions (with --exclude-outliers)
    retained_subjects.csv retained controls and their held-out fold
    normative_curves_initial.svg preliminary curves on all eligible controls (with --exclude-outliers)
"""

import argparse
import csv
import fnmatch
import math
import os
import sys

import numpy as np

from normative_inversion import NormativeAgeInversion
from posterior_single_subject import hdr_mask, normalise, segments
from simulate_regression_to_mean import RidgeLOO, likelihood_multimodal, linear_calibration

MISSING = {"", "na", "nan", "n/a", "none", "null", "-", "?", "#n/a"}


# ------------------------------------------------------------------ reading
def read_table(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        text = f.read()
    try:
        delim = csv.Sniffer().sniff(text[:20000], delimiters=",;\t").delimiter
    except csv.Error:
        delim = ","
    rows = list(csv.reader(text.splitlines(), delimiter=delim))
    rows = [r for r in rows if any(c.strip() for c in r)]
    header = [h.strip() for h in rows[0]]
    if len(set(header)) != len(header):
        sys.exit("Duplicate column names in the header.")
    body = [r + [""] * (len(header) - len(r)) for r in rows[1:]]
    cols = {h: [r[j].strip() for r in body] for j, h in enumerate(header)}
    return header, cols, delim


def to_float(values, decimal_comma):
    out = np.full(len(values), np.nan)
    for i, v in enumerate(values):
        if v.lower() in MISSING:
            continue
        if decimal_comma:
            v = v.replace(".", "").replace(",", ".") if v.count(",") == 1 and v.count(".") > 0 else v.replace(",", ".")
        try:
            out[i] = float(v)
        except ValueError:
            pass
    return out


def numeric_fraction(values, decimal_comma):
    present = [v for v in values if v.lower() not in MISSING]
    if not present:
        return 0.0
    return float(np.mean(np.isfinite(to_float(present, decimal_comma))))


def pick_column(header, wanted, candidates, what, required=True):
    if wanted:
        if wanted not in header:
            sys.exit(f"{what} column '{wanted}' not found. Columns: {', '.join(header)}")
        return wanted
    for h in header:
        if h.lower() in candidates:
            return h
    if required:
        sys.exit(f"No {what} column found; name it with --{what.lower()}-col. Columns: {', '.join(header)}")
    return None


# ------------------------------------------------------------------ preprocessing
class Preprocess:
    """ICV adjustment and log transform, with all parameters estimated on training controls only."""

    def __init__(self, icv_mode, log):
        self.icv_mode, self.log = icv_mode, log

    def _base(self, X, icv):
        if self.icv_mode == "ratio":
            X = X / icv[:, None]
        if self.log:
            if np.any(X <= 0):
                raise ValueError("--log needs positive values in every feature.")
            X = np.log(X)
        return X

    def fit(self, X, icv):
        X = self._base(X, icv)
        if self.icv_mode == "residual":
            c = icv - icv.mean()
            self.icv_mean_ = icv.mean()
            self.icv_slope_ = (c @ (X - X.mean(0))) / (c @ c)  # per feature
        return self

    def transform(self, X, icv):
        X = self._base(X, icv)
        if self.icv_mode == "residual":
            X = X - np.outer(icv - self.icv_mean_, self.icv_slope_)
        return X


# ------------------------------------------------------------------ estimation helpers
def make_model(df):
    return NormativeAgeInversion(df=df)


def fit_training_subset(X, age, icv, df, icv_mode, log,
                        exclude_outliers=False, z_threshold=1.96,
                        min_outlier_rois=1):
    """Single-pass age-dependent marginal QC, using only training controls."""
    pre = Preprocess(icv_mode, log).fit(X, icv)
    initial_pre = pre
    initial = None
    Z = pre.transform(X, icv)
    keep = np.ones(age.size, dtype=bool)
    z = np.full(Z.shape, np.nan)
    if exclude_outliers:
        initial = make_model(df).fit(Z, age)
        z = (initial._standardise(Z) - initial._mu(age)) / initial._sd(age)
        if not np.all(np.isfinite(z)):
            raise ValueError("Non-finite normative QC scores; inspect volumes and model.")
        keep = (np.abs(z) > z_threshold).sum(axis=1) < min_outlier_rois
        if keep.sum() < max(20, df + 2):
            raise ValueError(f"Only {keep.sum()} controls retained after QC; "
                             "inspect segmentations or use a less restrictive rule.")
        pre = Preprocess(icv_mode, log).fit(X[keep], icv[keep])
        Z = pre.transform(X[keep], icv[keep])
    return pre, Z, age[keep], keep, z, initial_pre, initial


def heldout_loglik(model, X, age):
    """Mean held-out log-likelihood of the features at the true age (for choosing the spline df)."""
    Xs = model._standardise(X)
    mu, sd = model._mu(age), model._sd(age)
    z = (Xs - mu) / sd
    w = np.linalg.solve(model.chol_, z.T).T
    logdet = 2.0 * np.sum(np.log(np.diag(model.chol_)))
    # Back in original units: add the log of the standardisation scale so models are comparable.
    ll = -0.5 * np.sum(w**2, 1) - np.sum(np.log(sd), 1) - 0.5 * logdet - np.sum(np.log(model.x_scale_))
    return float(np.mean(ll))


def ni_estimate(models, X):
    """Estimate, SE, posterior SD, 95% HDR and two-peak flag; ``models`` is one fit or several bootstrap fits."""
    m0 = models[0]
    grid, step = m0.grid_, m0.step
    est, se = m0.predict(X, return_std=True)
    ll = m0.log_likelihood(X)
    two = likelihood_multimodal(ll)
    if len(models) == 1:
        post = normalise(ll, step)
    else:
        post = np.zeros((X.shape[0], grid.size))
        for m in models[1:]:
            llb = m.log_likelihood(X)
            post += normalise(np.stack([np.interp(grid, m.grid_, r, left=-np.inf, right=-np.inf) for r in llb]), step)
        post /= len(models) - 1
    mean = post @ grid * step
    sd = np.sqrt(np.maximum(post @ grid**2 * step - mean**2, 0.0))
    mask = hdr_mask(post)
    hdr = [segments(grid, mask[i]) for i in range(X.shape[0])]
    return est, se, sd, hdr, two


def fit_models(X, age, df, n_boot, rng):
    models = [make_model(df).fit(X, age)]
    for _ in range(n_boot):
        b = rng.integers(0, age.size, age.size)
        models.append(make_model(df).fit(X[b], age[b]))
    return models


def age_folds(age, k, rng):
    """Fold labels balanced over age: sort by age, deal out blocks of k in random order."""
    order = np.argsort(age + rng.uniform(0, 1e-6, age.size))
    folds = np.empty(age.size, dtype=int)
    for s in range(0, age.size, k):
        block = order[s : s + k]
        folds[block] = rng.permutation(k)[: block.size]
    return folds


# ------------------------------------------------------------------ metrics and plots
def metrics(pred, age):
    err = pred - age
    slope = np.polyfit(age, pred, 1)[0]
    return {
        "MAE": np.mean(np.abs(err)), "RMSE": np.sqrt(np.mean(err**2)), "r": np.corrcoef(age, pred)[0, 1],
        "slope": slope, "corr(gap, age)": np.corrcoef(age, err)[0, 1], "mean gap": np.mean(err),
    }


def bias_bins(pred, age, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (age >= lo) & (age < hi) if hi != edges[-1] else (age >= lo) & (age <= hi)
        out.append((lo, hi, int(m.sum()), float(np.mean(pred[m] - age[m])) if m.any() else float("nan")))
    return out


def svg_pred_vs_true(age, preds, hdr_main, path):
    lo = 5 * math.floor(min(age.min(), *(p.min() for p in preds.values())) / 5) - 5
    hi = 5 * math.ceil(max(age.max(), *(p.max() for p in preds.values())) / 5) + 5
    W, H, pl, pr, pt, pb = 420, 420, 55, 20, 40, 50
    pw, ph = W - pl - pr, H - pt - pb
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W * len(preds)}" height="{H}" '
           f'font-family="Arial, sans-serif" font-size="12"><rect width="100%" height="100%" fill="white"/>']
    colors = {"normative inversion": "#1F4E8C", "ridge": "#B04A18", "ridge + bias correction": "#8A877F"}
    for k, (name, p) in enumerate(preds.items()):
        x0 = k * W

        def sx(v):
            return x0 + pl + (v - lo) / (hi - lo) * pw

        def sy(v):
            return pt + (hi - v) / (hi - lo) * ph

        out.append(f'<text x="{x0 + pl + pw / 2}" y="22" text-anchor="middle" font-weight="bold">{name}</text>')
        for v in range(int(lo), int(hi) + 1, 10):
            out.append(f'<line x1="{sx(lo)}" x2="{sx(hi)}" y1="{sy(v)}" y2="{sy(v)}" stroke="#eee"/>')
            out.append(f'<line x1="{sx(v)}" x2="{sx(v)}" y1="{sy(lo)}" y2="{sy(hi)}" stroke="#eee"/>')
            out.append(f'<text x="{sx(lo) - 6}" y="{sy(v) + 4}" text-anchor="end" fill="#555">{v}</text>')
            out.append(f'<text x="{sx(v)}" y="{sy(lo) + 16}" text-anchor="middle" fill="#555">{v}</text>')
        out.append(f'<rect x="{sx(lo)}" y="{sy(hi)}" width="{pw}" height="{ph}" fill="none" stroke="#999"/>')
        out.append(f'<line x1="{sx(lo)}" y1="{sy(lo)}" x2="{sx(hi)}" y2="{sy(hi)}" stroke="#333" stroke-dasharray="5 4"/>')
        c = colors.get(name, "#333")
        if name == "normative inversion":
            for a, (s0, s1) in zip(age, hdr_main):
                out.append(f'<line x1="{sx(a):.1f}" x2="{sx(a):.1f}" y1="{sy(max(min(s0, hi), lo)):.1f}" '
                           f'y2="{sy(max(min(s1, hi), lo)):.1f}" stroke="{c}" stroke-opacity="0.18"/>')
        for a, v in zip(age, p):
            out.append(f'<circle cx="{sx(a):.1f}" cy="{sy(min(max(v, lo), hi)):.1f}" r="3.2" fill="{c}" '
                       f'fill-opacity="0.75"/>')
        b, a0 = np.polyfit(age, p, 1)
        out.append(f'<line x1="{sx(age.min()):.1f}" y1="{sy(b * age.min() + a0):.1f}" x2="{sx(age.max()):.1f}" '
                   f'y2="{sy(b * age.max() + a0):.1f}" stroke="{c}" stroke-width="2"/>')
        out.append(f'<text x="{sx(lo) + 8}" y="{sy(hi) + 18}" fill="#333">N = {len(age)}, MAE {np.mean(np.abs(p - age)):.1f} y, '
                   f'slope {b:.2f}</text>')
        out.append(f'<text x="{x0 + pl + pw / 2}" y="{H - 10}" text-anchor="middle">true age (years)</text>')
    out.append(f'<text x="14" y="{pt + ph / 2}" transform="rotate(-90 14 {pt + ph / 2})" text-anchor="middle">'
               f'predicted age (years)</text></svg>')
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))

def svg_pred_vs_true_flex(age, preds, hdr_main, path):
    # Version of previous formula but ajusting x and y axes to the available data
    xlo = 10 * math.floor(age.min() / 10) - 10
    xhi = 10 * math.ceil(age.max() / 10) + 10
    W, H, pl, pr, pt, pb = 420, 420, 55, 20, 40, 50
    pw, ph = W - pl - pr, H - pt - pb
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W * len(preds)}" height="{H}" '
        f'font-family="Arial, sans-serif" font-size="12">'
        f'<rect width="100%" height="100%" fill="white"/>']
    colors = {"normative inversion": "#1F4E8C", "ridge": "#B04A18", "ridge + bias correction": "#8A877F"}
    for k, (name, p) in enumerate(preds.items()):

        x0 = k * W
        y_values = list(p)
        if name == "normative inversion":
            for s0, s1 in hdr_main:
                y_values.extend([s0, s1])

        ylo = 10 * math.floor(min(y_values) / 10) - 10
        yhi = 10 * math.ceil(max(y_values) / 10) + 10

        def sx(v):
            return x0 + pl + (v - xlo) / (xhi - xlo) * pw

        def sy(v):
            return pt + (yhi - v) / (yhi - ylo) * ph

        out.append(f'<text x="{x0 + pl + pw / 2}" y="22" text-anchor="middle" font-weight="bold">{name}</text>')

        for v in range(int(ylo), int(yhi) + 1, 10):
            out.append(f'<line x1="{sx(xlo)}" x2="{sx(xhi)}" y1="{sy(v)}" y2="{sy(v)}" stroke="#eee"/>')
            out.append(f'<text x="{sx(xlo) - 6}" y="{sy(v) + 4}" text-anchor="end" fill="#555">{v}</text>')

        for v in range(int(xlo), int(xhi) + 1, 10):
            out.append(f'<line x1="{sx(v)}" x2="{sx(v)}" y1="{sy(ylo)}" y2="{sy(yhi)}" stroke="#eee"/>')
            out.append(f'<text x="{sx(v)}" y="{sy(ylo) + 16}" text-anchor="middle" fill="#555">{v}</text>')
        out.append(f'<rect x="{sx(xlo)}" y="{sy(yhi)}" width="{pw}" height="{ph}" fill="none" stroke="#999"/>')

        dmin = max(xlo, ylo)
        dmax = min(xhi, yhi)

        if dmin < dmax:
            out.append(f'<line x1="{sx(dmin)}" y1="{sy(dmin)}" x2="{sx(dmax)}" y2="{sy(dmax)}" stroke="#333" stroke-dasharray="5 4"/>')

        c = colors.get(name, "#333")

        if name == "normative inversion":
            for a, (s0, s1) in zip(age, hdr_main):
                out.append(f'<line x1="{sx(a):.1f}" x2="{sx(a):.1f}" y1="{sy(np.clip(s0, ylo, yhi)):.1f}" y2="{sy(np.clip(s1, ylo, yhi)):.1f}" stroke="{c}" stroke-opacity="0.18"/>')

        for a, v in zip(age, p):
            out.append(f'<circle cx="{sx(a):.1f}" cy="{sy(np.clip(v, ylo, yhi)):.1f}" r="3.2" fill="{c}" fill-opacity="0.75"/>')

        b, a0 = np.polyfit(age, p, 1)
        y_start = np.clip(b * age.min() + a0, ylo, yhi)
        y_end = np.clip(b * age.max() + a0, ylo, yhi)
        out.append(f'<line x1="{sx(age.min()):.1f}" y1="{sy(y_start):.1f}" x2="{sx(age.max()):.1f}" y2="{sy(y_end):.1f}" stroke="{c}" stroke-width="2"/>')
        out.append(f'<text x="{sx(xlo) + 8}" y="{sy(yhi) + 18}" fill="#333"> MAE {np.mean(np.abs(p - age)):.1f} y, slope {b:.2f}</text>')
        out.append(f'<text x="{x0 + pl + pw / 2}" y="{H - 10}" text-anchor="middle">true age (years)</text>')
    out.append(f'<text x="14" y="{pt + ph / 2}" transform="rotate(-90 14 {pt + ph / 2})" text-anchor="middle">predicted age (years)</text></svg>')
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def svg_curves(model, X, age, names, path, label):
    p = len(names)
    cols = min(4, p)
    rows = math.ceil(p / cols)
    W, H, pl, pr, pt, pb = 260, 200, 52, 12, 30, 34
    pw, ph = W - pl - pr, H - pt - pb
    t = np.linspace(model.age_lo_, model.age_hi_, 120)
    mu = model._mu(t) * model.x_scale_ + model.x_mean_
    sd = model._sd(t) * model.x_scale_
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{cols * W}" height="{rows * H + 24}" '
           f'font-family="Arial, sans-serif" font-size="11"><rect width="100%" height="100%" fill="white"/>',
           f'<text x="8" y="{rows * H + 16}" fill="#555">{label}; line: fitted mean, band: 95% of controls; '
           f'x axis: age {model.age_lo_:.0f}-{model.age_hi_:.0f}</text>']
    for j, name in enumerate(names):
        x0, y0 = (j % cols) * W, (j // cols) * H
        ylo = min(X[:, j].min(), (mu[:, j] - 1.96 * sd[:, j]).min())
        yhi = max(X[:, j].max(), (mu[:, j] + 1.96 * sd[:, j]).max())
        pad = 0.05 * (yhi - ylo + 1e-12)
        ylo, yhi = ylo - pad, yhi + pad

        def sx(v):
            return x0 + pl + (v - model.age_lo_) / (model.age_hi_ - model.age_lo_ + 1e-12) * pw

        def sy(v):
            return y0 + pt + (yhi - v) / (yhi - ylo) * ph

        out.append(f'<text x="{x0 + pl}" y="{y0 + 18}" font-weight="bold">{name[:34]}</text>')
        band = [f"{sx(a):.1f},{sy(v):.1f}" for a, v in zip(t, mu[:, j] + 1.96 * sd[:, j])]
        band += [f"{sx(a):.1f},{sy(v):.1f}" for a, v in zip(t[::-1], (mu[:, j] - 1.96 * sd[:, j])[::-1])]
        out.append(f'<polygon points="{" ".join(band)}" fill="#1F4E8C" fill-opacity="0.12"/>')
        for a, v in zip(age, X[:, j]):
            out.append(f'<circle cx="{sx(a):.1f}" cy="{sy(v):.1f}" r="2.3" fill="#16202E" fill-opacity="0.6"/>')
        out.append(f'<polyline points="{" ".join(f"{sx(a):.1f},{sy(v):.1f}" for a, v in zip(t, mu[:, j]))}" '
                   f'fill="none" stroke="#1F4E8C" stroke-width="2"/>')
        out.append(f'<rect x="{x0 + pl}" y="{y0 + pt}" width="{pw}" height="{ph}" fill="none" stroke="#aaa"/>')
        for v in (ylo + pad, yhi - pad):
            out.append(f'<text x="{x0 + pl - 4}" y="{sy(v) + 4}" text-anchor="end" fill="#555">{v:.3g}</text>')
        for v in (model.age_lo_, model.age_hi_):
            out.append(f'<text x="{sx(v)}" y="{y0 + pt + ph + 14}" text-anchor="middle" fill="#555">{v:.0f}</text>')
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table", help="CSV/TSV file, one row per subject")
    ap.add_argument("--age-col", help="age column (default: a column named age)")
    ap.add_argument("--id-col", help="subject ID column (default: a column named id/subject, else row number)")
    ap.add_argument("--features", help="comma-separated feature columns, wildcards allowed (default: all numeric)")
    ap.add_argument("--exclude", default="", help="comma-separated columns to leave out of the default feature set")
    ap.add_argument("--group-col", help="column with the group label (e.g. diagnosis)")
    ap.add_argument("--train-groups", help="comma-separated group values that are controls (needed with --group-col)")
    ap.add_argument("--icv-col", help="intracranial volume column, for head-size adjustment of the volumes")
    ap.add_argument("--icv-adjust", choices=["residual", "ratio", "none"], default="residual",
                    help="with --icv-col: regress ICV out (fitted on training controls) or divide by ICV")
    ap.add_argument("--log", action="store_true", help="log-transform the features (after an ICV ratio)")
    ap.add_argument("--df", default="3", help="spline df of the mean curves, or 'auto' (2-5, by held-out likelihood)")
    ap.add_argument("--folds", type=int, default=10, help="cross-validation folds over the controls")
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="B > 0: intervals from B bootstrap refits (adds curve uncertainty; slower)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", help="output folder (default results/run_<table name>)")
    ap.add_argument("--exclude-outliers", action="store_true",
                    help="exclude controls once, before cross-validation, using a global age-dependent reference")
    ap.add_argument("--outlier-z", type=float, default=1.96)
    ap.add_argument("--outlier-min-rois", type=int, default=1)
    args = ap.parse_args()
    if not np.isfinite(args.outlier_z) or args.outlier_z <= 0 or args.outlier_min_rois < 1:
        ap.error("outlier-z must be positive and outlier-min-rois >= 1")
    if args.exclude_outliers and args.df == "auto":
        ap.error("Use a fixed --df (e.g. 3) to define the preliminary global QC model.")

    header, cols, delim = read_table(args.table)
    dec_comma = delim == ";"
    age_col = pick_column(header, args.age_col, {"age", "age_years", "ageyears", "age_at_scan", "leeftijd"}, "Age")
    id_col = pick_column(header, args.id_col, {"id", "subject", "subject_id", "subjectid", "participant_id", "sub"},
                         "ID", required=False)
    for c in (args.group_col, args.icv_col):
        if c and c not in header:
            sys.exit(f"Column '{c}' not found. Columns: {', '.join(header)}")
    if args.group_col and not args.train_groups:
        sys.exit("--group-col needs --train-groups (the group value(s) of the controls).")

    reserved = {age_col, id_col, args.group_col, args.icv_col}
    if args.features:
        feats = []
        for pat in [p.strip() for p in args.features.split(",") if p.strip()]:
            hits = [h for h in header if fnmatch.fnmatchcase(h, pat) and h not in reserved]
            if not hits:
                sys.exit(f"--features pattern '{pat}' matches no column.")
            feats += [h for h in hits if h not in feats]
    else:
        excl = {e.strip() for e in args.exclude.split(",") if e.strip()}
        feats = [h for h in header if h not in reserved and h not in excl and numeric_fraction(cols[h], dec_comma) > 0.9]
    if not feats:
        sys.exit("No feature columns.")

    if args.outlier_min_rois > len(feats):
        ap.error("outlier-min-rois exceeds the number of features")

    n_all = len(cols[age_col])
    ids = np.array(cols[id_col]) if id_col else np.array([str(i + 1) for i in range(n_all)])
    age = to_float(cols[age_col], dec_comma)
    X = np.column_stack([to_float(cols[h], dec_comma) for h in feats])
    icv = to_float(cols[args.icv_col], dec_comma) if args.icv_col else np.ones(n_all)
    icv_mode = args.icv_adjust if args.icv_col else "none"
    group = np.array(cols[args.group_col]) if args.group_col else np.array(["all"] * n_all)
    is_ctrl = np.isin(group, [g.strip() for g in args.train_groups.split(",")]) if args.group_col else np.ones(n_all, bool)

    complete = np.all(np.isfinite(X), axis=1) & np.isfinite(icv)
    if icv_mode != "none":
        complete &= icv > 0
    dropped = ids[~complete]
    train = complete & is_ctrl & np.isfinite(age)
    apply_ = complete & ~train
    n_tr = int(train.sum())
    if n_tr < 20:
        sys.exit(f"Only {n_tr} controls with complete data and age; too few to fit the model.")
    if args.folds < 2 or args.folds > n_tr:
        sys.exit("--folds must be between 2 and the number of controls.")

    out_dir = args.out or os.path.join("results", "run_" + os.path.splitext(os.path.basename(args.table))[0])
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        ap.error("Output directory is not empty; choose a fresh --out directory to avoid mixing experiments.")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ---- single global QC BEFORE assigning any cross-validation folds
    # Keep the application mask defined above: rejected controls must never become application subjects.
    eligible_idx = np.flatnonzero(train)
    n_eligible = len(eligible_idx)
    X_eligible, age_eligible, icv_eligible = X[train], age[train], icv[train]
    keep_final = np.ones(n_eligible, dtype=bool)
    excluded_ids = ids[eligible_idx[:0]]
    label = "controls after " + ("ICV " + icv_mode + " adjustment" if icv_mode != "none" else "no ICV adjustment") + (", log" if args.log else "")
    if args.exclude_outliers:
        _, _, _, keep_final, z_final, initial_pre, initial = fit_training_subset(
            X_eligible, age_eligible, icv_eligible, int(args.df), icv_mode, args.log,
            True, args.outlier_z, args.outlier_min_rois)
        excluded_ids = ids[eligible_idx[~keep_final]]
        qc_fields = ["id", "age", "retained", "n_flagged_rois", "flagged_rois", *[f"z_{name}" for name in feats]]
        qc_rows = []
        for idx, retained, scores in zip(eligible_idx, keep_final, z_final):
            flagged = np.abs(scores) > args.outlier_z
            qc_rows.append([ids[idx], age[idx], int(retained), int(flagged.sum()),
                            "|".join(name for name, flag in zip(feats, flagged) if flag), *scores.tolist()])
        for filename, rows in (("qc_final.csv", qc_rows),
                               ("excluded_subjects.csv", [r for r in qc_rows if r[2] == 0])):
            with open(os.path.join(out_dir, filename), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(qc_fields)
                w.writerows(rows)
        svg_curves(initial, initial_pre.transform(X_eligible, icv_eligible), age_eligible, feats,
                   os.path.join(out_dir, "normative_curves_initial.svg"),
                   f"Initial global fit, N={n_eligible}; {label}")

    # Freeze the retained dataset. No further QC inside the folds.
    tr_idx = eligible_idx[keep_final]
    Xtr, atr, itr = X[tr_idx], age[tr_idx], icv[tr_idx]
    n_tr = len(atr)
    if args.folds > n_tr:
        ap.error("--folds exceeds the number of retained controls.")
    if np.ptp(atr) <= 0:
        ap.error("Retained controls need variation in chronological age.")
    print(f"Eligible controls: {n_eligible}; retained before CV: {n_tr}; excluded: {len(excluded_ids)}")
    print("Excluded subject IDs: " + (", ".join(excluded_ids) if len(excluded_ids) else "none"))
    folds = age_folds(atr, args.folds, rng)
    with open(os.path.join(out_dir, "retained_subjects.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "age", "heldout_fold"])
        w.writerows(zip(ids[tr_idx], atr, folds + 1))

    # ---- spline df
    if args.df == "auto":
        scores = {}
        for d in (2, 3, 4, 5):
            ll = []
            for k in range(args.folds):
                tr, te = folds != k, folds == k
                pre = Preprocess(icv_mode, args.log).fit(Xtr[tr], itr[tr])
                m = make_model(d).fit(pre.transform(Xtr[tr], itr[tr]), atr[tr])
                ll.append(heldout_loglik(m, pre.transform(Xtr[te], itr[te]), atr[te]) * te.sum())
            scores[d] = sum(ll) / n_tr
        df = max(scores, key=scores.get)
        with open(os.path.join(out_dir, "df_selection.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["df", "heldout_loglik_per_subject"])
            w.writerows([[d, f"{s:.3f}"] for d, s in scores.items()])
    else:
        df = int(args.df)

    # ---- cross-validated estimates on the fixed retained controls
    est, se, psd = (np.full(n_tr, np.nan) for _ in range(3))
    two = np.zeros(n_tr, bool)
    hdr = [None] * n_tr
    r_raw, r_cal = np.full(n_tr, np.nan), np.full(n_tr, np.nan)
    for k in range(args.folds):
        tr, te = folds != k, folds == k
        # All rows in Xtr are already retained. Fit preprocessing anew on training only.
        pre = Preprocess(icv_mode, args.log).fit(Xtr[tr], itr[tr])
        Ztr = pre.transform(Xtr[tr], itr[tr])
        Zte = pre.transform(Xtr[te], itr[te])
        atr_clean = atr[tr]
        print(f"Fold {k+1}: {tr.sum()} retained training controls, {te.sum()} retained test controls")
        models = fit_models(Ztr, atr_clean, df, args.bootstrap, rng)
        e, s, sd_, h, t2 = ni_estimate(models, Zte)
        est[te], se[te], psd[te], two[te] = e, s, sd_, t2
        for i, hh in zip(np.flatnonzero(te), h):
            hdr[i] = hh
        ridge = RidgeLOO().fit(Ztr, atr_clean)
        r_raw[te] = ridge.predict(Zte)
        r_cal[te] = linear_calibration(ridge.loo_pred, atr_clean)(r_raw[te])

    if not (np.all(np.isfinite(est)) and np.all(np.isfinite(r_raw)) and np.all(np.isfinite(r_cal))
            and all(h is not None and len(h) > 0 for h in hdr)):
        raise ValueError("Missing or invalid predictions for retained controls; inspect the model fits.")

    # ---- final model on exactly the same fixed retained controls
    pre = Preprocess(icv_mode, args.log).fit(Xtr, itr)
    Ztr_all = pre.transform(Xtr, itr)
    atr_final = atr
    final = fit_models(Ztr_all, atr_final, df, args.bootstrap, rng)
    if apply_.any():
        Zap = pre.transform(X[apply_], icv[apply_])
        a_est, a_se, a_sd, a_hdr, a_two = ni_estimate(final, Zap)
        ridge = RidgeLOO().fit(Ztr_all, atr_final)
        a_rraw = ridge.predict(Zap)
        a_rcal = linear_calibration(ridge.loo_pred, atr_final)(a_rraw)

    # ---- predictions.csv
    def main_piece(segs, e):
        for a, b in segs:
            if a - 1e-9 <= e <= b + 1e-9:
                return a, b
        return min(segs, key=lambda s: min(abs(s[0] - e), abs(s[1] - e)))

    def hdr_text(segs):
        return " | ".join(f"{a:.1f}-{b:.1f}" for a, b in segs)

    fields = ["id", "group", "role", "age", "brain_age_ni", "gap_ni", "se_ni", "posterior_sd", "hdr95", "hdr95_lo",
              "hdr95_hi", "age_in_hdr95", "two_peaked", "brain_age_ridge", "brain_age_ridge_corrected", "fold"]
    out_rows = []
    for j, i in enumerate(tr_idx):
        lo, hi = main_piece(hdr[j], est[j])
        inside = any(a - 0.05 <= atr[j] <= b + 0.05 for a, b in hdr[j])
        out_rows.append([ids[i], group[i], "control (out-of-fold)", f"{age[i]:.2f}", f"{est[j]:.2f}",
                         f"{est[j] - age[i]:.2f}", f"{se[j]:.2f}", f"{psd[j]:.2f}", hdr_text(hdr[j]), f"{lo:.1f}",
                         f"{hi:.1f}", int(inside), int(two[j]), f"{r_raw[j]:.2f}", f"{r_cal[j]:.2f}", folds[j] + 1])
    if apply_.any():
        for j, i in enumerate(np.nonzero(apply_)[0]):
            lo, hi = main_piece(a_hdr[j], a_est[j])
            has_age = np.isfinite(age[i])
            inside = any(a - 0.05 <= age[i] <= b + 0.05 for a, b in a_hdr[j]) if has_age else ""
            out_rows.append([ids[i], group[i], "applied (final model)", f"{age[i]:.2f}" if has_age else "",
                             f"{a_est[j]:.2f}", f"{a_est[j] - age[i]:.2f}" if has_age else "", f"{a_se[j]:.2f}",
                             f"{a_sd[j]:.2f}", hdr_text(a_hdr[j]), f"{lo:.1f}", f"{hi:.1f}",
                             int(inside) if has_age else "", int(a_two[j]), f"{a_rraw[j]:.2f}", f"{a_rcal[j]:.2f}", ""])
    with open(os.path.join(out_dir, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(out_rows)

    # ---- summary
    atr_eval = atr  # every retained control, once out-of-fold
    hdr_eval = hdr
    est_eval, se_eval, two_eval = est, se, two
    methods = {"normative inversion": est_eval, "ridge": r_raw,
               "ridge + bias correction": r_cal}
    valid_eval = len(atr_eval) >= 2 and np.ptp(atr_eval) > 0
    if valid_eval:
        edges = [atr_eval.min()] + [e for e in (30, 45, 60) if atr_eval.min() < e < atr_eval.max()] + [atr_eval.max() + 1e-9]
        in_hdr = np.array([any(a - 0.05 <= t <= b + 0.05 for a, b in segs) for t, segs in zip(atr_eval, hdr_eval)])
        in_se = np.abs(est_eval - atr_eval) <= 1.96 * se_eval
    lines = [
        f"Brain age by normative inversion: {os.path.abspath(args.table)}",
        f"controls used for training: {n_tr} (age {atr.min():.1f}-{atr.max():.1f}); applied to: {int(apply_.sum())}; "
        f"dropped for missing values: {len(dropped)}" + (f" ({', '.join(dropped[:20])}{' ...' if len(dropped) > 20 else ''})" if len(dropped) else ""),
        f"features ({len(feats)}): {', '.join(feats)}",
        f"ICV adjustment: {icv_mode}" + (f" ({args.icv_col})" if args.icv_col else "") + f"; log: {args.log}; "
        f"spline df: {df}{' (auto)' if args.df == 'auto' else ''}; folds: {args.folds}; bootstrap: {args.bootstrap}; "
        f"seed: {args.seed}",
        f"Final training controls retained: {len(atr_final)}/{n_eligible} "
        f"(age {atr_final.min():.1f}-{atr_final.max():.1f}); "
        f"QC: {args.exclude_outliers}; threshold: {args.outlier_z}; "
        f"minimum flagged ROIs: {args.outlier_min_rois}",
        "",
        f"AHEAD controls predicted / plotted: {len(atr_eval)}/{n_eligible}",
        f"AHEAD controls excluded before cross-validation: {len(excluded_ids)}/{n_eligible}",
        "Out-of-fold performance conditional on global pre-CV age-dependent QC"
        if args.exclude_outliers else "Out-of-fold performance on all eligible controls",
        f"{'method':<26}{'MAE':>7}{'RMSE':>7}{'r':>7}{'slope':>7}{'corr(gap,age)':>15}{'mean gap':>10}",
    ]
    if valid_eval:
        for name, p in methods.items():
            m = metrics(p, atr_eval)
            lines.append(f"{name:<26}{m['MAE']:>7.2f}{m['RMSE']:>7.2f}{m['r']:>7.2f}{m['slope']:>7.2f}"
                         f"{m['corr(gap, age)']:>15.2f}{m['mean gap']:>10.2f}")
        lines += ["", "Mean gap (predicted - true) per age bin", f"{'age':<12}{'n':>4}" + "".join(f"{n:>26}" for n in methods)]
        bins = {name: bias_bins(p, atr_eval, edges) for name, p in methods.items()}
        for b in range(len(edges) - 1):
            lo, hi, n, _ = bins["ridge"][b]
            lines.append(f"{f'{lo:.0f}-{hi:.0f}':<12}{n:>4}" + "".join(f"{bins[nm][b][3]:>26.2f}" for nm in methods))
        lines += [
            "",
            f"95% interval coverage (controls): highest-density interval {in_hdr.mean():.0%}, estimate +/- 1.96 SE "
            f"{in_se.mean():.0%}; two-peaked likelihoods {two_eval.mean():.0%}; median interval width "
            f"{np.median([sum(b - a for a, b in s) for s in hdr_eval]):.1f} y",
            "",
            "Notes: controls' estimates are out-of-fold. 'ridge + bias correction' fits pred = a*age + b on training",
            "leave-one-out predictions and inverts it; it uses no test ages. A slope near 1 and corr(gap, age) near 0 mean",
            "little regression to the mean. With n of about 100 and many ROIs, check normative_curves.svg for poor fits.",
        ]
    else:
        lines.append("Too few retained test subjects or no age variation: metrics and scatter omitted.")
    if args.exclude_outliers:
        lines += [
            "",
            f"Controls excluded as volumetric outliers before CV: {len(excluded_ids)}/{n_eligible}",
            "Excluded subject IDs: " + (", ".join(excluded_ids) if len(excluded_ids) else "none"),
            "See qc_final.csv, excluded_subjects.csv and retained_subjects.csv for details.",
            "Global QC uses all controls' true ages before splitting. Predictive fits are out-of-fold, but selection",
            "is not independent of held-out data. Metrics are exploratory and conditional on the fixed retained subset.",
        ]
    if len(feats) > n_tr / 5:
        lines.append(f"Warning: {len(feats)} features for {n_tr} controls; consider fewer ROIs (or bilateral sums).")
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    if valid_eval:
        main_pieces = [main_piece(h, e) for h, e in zip(hdr_eval, est_eval)]
        svg_pred_vs_true(atr_eval, methods, main_pieces, os.path.join(out_dir, "pred_vs_true.svg"))
        svg_pred_vs_true_flex(atr_eval, methods, main_pieces, os.path.join(out_dir, "pred_vs_true_flex.svg"))
    elif os.path.exists(os.path.join(out_dir, "pred_vs_true.svg")):
        os.remove(os.path.join(out_dir, "pred_vs_true.svg"))
    label = "controls after " + ("ICV " + icv_mode + " adjustment" if icv_mode != "none" else "no ICV adjustment") + \
            (", log" if args.log else "")
    svg_curves(final[0], Ztr_all, atr_final, feats, os.path.join(out_dir, "normative_curves.svg"),
               f"Final fit, N={n_tr}; {label}")
    print(f"\nwritten to {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
