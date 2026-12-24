"""Simulation check: does normative inversion remove the regression to the mean of brain-age regression?

Synthetic ROI features (R1, R2*, QSM medians and IQRs) are generated from known age trajectories with
heteroscedastic, correlated noise, including an early iron plateau. Four estimators are compared:

- ridge:            ridge regression of age on the features (penalty by leave-one-out CV); stands in for any
                    regression trained with an MSE loss, CNN included
- ridge+calib:      ridge, then the linear calibration pred = a*age + b fitted on the training leave-one-out
                    predictions and inverted at test time, (pred - b) / a; uses no test ages
- NI posterior mean normative model, posterior mean under the training age distribution (shows that the prior is
                    what causes the shrinkage)
- NI ML (proposed): normative model, maximum likelihood (flat prior)

Two training sets: AHEAD-like (n = 84, i.e. 80% of 105, more subjects at the young and old ends) and ABRIM-like
(n = 293, ages spread evenly). Test subjects have ages uniform over 19-80 so that the bias can be read per age.

Usage (from this folder):
    python simulate_regression_to_mean.py [--reps 50] [--out results] [--features {all,r1,r1_r2s}]

``--features`` selects the columns used by all estimators (the generative model always simulates all 12 features, so
the same subjects are compared): ``r1`` = R1 medians + the 2 null features, ``r1_r2s`` = R1 + all R2* features
(medians and IQR) + nulls, ``all`` = all 12 (default).

Writes <out>/summary.csv, <out>/bias_by_age.csv, <out>/bias_by_age.svg, <out>/predicted_vs_true.csv and
<out>/predicted_vs_true.svg, and prints the summary table.
"""

import argparse
import csv
import os
import time

import numpy as np

from normative_inversion import NormativeAgeInversion

AGE_LO, AGE_HI = 19.0, 80.0


# ---------------------------------------------------------------- generative model
def _unit(t):
    return (np.asarray(t, dtype=float) - AGE_LO) / (AGE_HI - AGE_LO)  # 0 at 19, 1 at 80


# name, mean trajectory as a function of age (roughly spanning 0..1), effect size in noise-SD units,
# increase of the noise SD from age 19 to age 80 (relative)
FEATURES = [
    ("R1_putamen_median", lambda t: 1 - ((t - 45) / 35) ** 2, 1.0, 0.2),
    ("R1_thalamus_median", lambda t: 1 - ((t - 40) / 40) ** 2, 1.0, 0.2),
    ("R1_caudate_median", lambda t: 1 - ((t - 50) / 35) ** 2, 0.6, 0.2),
    ("R1_whitematter_median", lambda t: 1 - ((t - 35) / 45) ** 2, 1.2, 0.2),
    ("R2s_putamen_median", lambda t: 1 - np.exp(-(t - 10) / 30), 1.4, 0.5),
    ("R2s_pallidum_median", lambda t: 1 - np.exp(-(t - 5) / 12), 1.4, 0.5),  # plateau from about 40
    ("QSM_caudate_median", lambda t: _unit(t), 1.0, 0.3),
    ("QSM_nigra_median", lambda t: 1 - np.exp(-(t - 5) / 20), 1.0, 0.3),
    ("R2s_putamen_IQR", lambda t: np.clip(_unit(t), 0, None) ** 2, 1.5, 0.6),  # heterogeneity rises late
    ("QSM_pallidum_IQR", lambda t: np.clip(_unit(t), 0, None) ** 1.5, 1.2, 0.6),
    ("null_1", lambda t: 0.0 * t, 0.0, 0.0),
    ("null_2", lambda t: 0.0 * t, 0.0, 0.0),
]
FEATURE_SETS = {
    "all": None,
    "r1": ("R1_", "null_"),
    "r1_r2s": ("R1_", "R2s_", "null_"),
}


def feature_columns(feature_set):
    """Indices of the columns of FEATURES used for a feature set (selected by name prefix)."""
    prefixes = FEATURE_SETS[feature_set]
    return [j for j, (name, *_) in enumerate(FEATURES) if prefixes is None or name.startswith(prefixes)]


SHARED_NOISE = 0.3  # fraction of noise variance shared by all features (e.g. B1 or global scaling)


def simulate_features(age, rng, effect=1.0):
    age = np.asarray(age, dtype=float)
    n, p = age.size, len(FEATURES)
    mean = np.column_stack([effect * a * f(age) for _, f, a, _ in FEATURES])
    sd = np.column_stack([1.0 + h * _unit(age) for *_, h in FEATURES])
    shared = rng.standard_normal((n, 1))
    noise = np.sqrt(SHARED_NOISE) * shared + np.sqrt(1 - SHARED_NOISE) * rng.standard_normal((n, p))
    return mean + sd * noise


def sample_ages(kind, n, rng):
    if kind == "ahead":
        # More subjects at the young and old ends, as in the AHEAD splits.
        parts = rng.choice(3, size=n, p=[0.4, 0.2, 0.4])
        lo = np.array([19.0, 30.0, 55.0])[parts]
        hi = np.array([30.0, 55.0, 80.0])[parts]
        return rng.uniform(lo, hi)
    if kind == "abrim":
        return rng.uniform(18.0, 79.0, n)
    raise ValueError(kind)


# ------------------------------------------------------------------ baselines
class RidgeLOO:
    """Ridge regression with the penalty chosen by exact leave-one-out error (closed form via the SVD)."""

    def __init__(self, alphas=np.logspace(-3, 4, 36)):
        self.alphas = alphas

    def fit(self, X, y):
        self.xm, self.xs = X.mean(0), np.maximum(X.std(0), 1e-12)
        self.ym = y.mean()
        Xs, yc = (X - self.xm) / self.xs, y - self.ym
        U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
        Uty = U.T @ yc
        best = None
        for a in self.alphas:
            d = s**2 / (s**2 + a)
            fit = U @ (d * Uty)
            # Leverage of the intercept (centering) adds 1/n.
            h = np.sum(U**2 * d, axis=1) + 1.0 / len(y)
            loo = (yc - fit) / (1 - h)
            mse = np.mean(loo**2)
            if best is None or mse < best[0]:
                best = (mse, a, yc - loo)
        _, self.alpha, loo_fit = best
        self.coef = Vt.T @ ((s / (s**2 + self.alpha)) * Uty)
        self.loo_pred = loo_fit + self.ym
        return self

    def predict(self, X):
        return ((X - self.xm) / self.xs) @ self.coef + self.ym


def linear_calibration(train_pred, train_age):
    """Fit pred = a*age + b on training (out-of-sample) predictions; return the inverse map."""
    a, b = np.polyfit(train_age, train_pred, 1)
    return lambda pred: (pred - b) / a


# ------------------------------------------------------------------- metrics
BINS = np.arange(AGE_LO, AGE_HI + 1e-9, 5.0)


def metrics(pred, age):
    err = pred - age
    young, old = age < 30, age >= 65
    return {
        "MAE": np.mean(np.abs(err)),
        "slope": np.polyfit(age, pred, 1)[0],
        "bias_19_30": np.mean(err[young]),
        "bias_65_80": np.mean(err[old]),
        "MAE_19_30": np.mean(np.abs(err[young])),
        "MAE_65_80": np.mean(np.abs(err[old])),
        "SD_err_19_30": np.std(err[young], ddof=1),
        "frac_err_gt15_19_30": np.mean(np.abs(err[young]) > 15.0),
    }


def likelihood_multimodal(loglik, tol=3.0):
    """True per row (subject) if the log-likelihood over the grid has more than one local maximum within ``tol``
    log-units of the global maximum. Grid end points count as local maxima when they exceed their neighbour."""
    ll = np.atleast_2d(loglik)
    left = np.concatenate([np.full((ll.shape[0], 1), -np.inf), ll[:, :-1]], axis=1)
    right = np.concatenate([ll[:, 1:], np.full((ll.shape[0], 1), -np.inf)], axis=1)
    is_max = (ll > left) & (ll >= right)  # plateaus count once (their left edge)
    near = ll >= ll.max(axis=1, keepdims=True) - tol
    return np.sum(is_max & near, axis=1) > 1


def binned_bias(pred, age):
    idx = np.clip(np.digitize(age, BINS) - 1, 0, BINS.size - 2)
    return np.array([np.mean((pred - age)[idx == k]) for k in range(BINS.size - 1)])


FINE_BINS = np.linspace(AGE_LO, AGE_HI, 25)  # 24 bins of about 2.5 years, for the predicted-vs-true curves


def binned_mean(pred, age):
    """Mean true age and mean predicted age per fine age bin."""
    idx = np.clip(np.digitize(age, FINE_BINS) - 1, 0, FINE_BINS.size - 2)
    k = range(FINE_BINS.size - 1)
    return np.array([age[idx == i].mean() for i in k]), np.array([pred[idx == i].mean() for i in k])


METHODS = ["ridge", "ridge+calib", "NI posterior mean", "NI ML (proposed)"]


def run_scenario(kind, n_train, reps, n_test, effect, seed, n_scatter=400, cols=None):
    """Returns per-repetition metrics, mean bias per 5-year bin, coverage, the mean predicted age per fine bin
    (averaged over repetitions) and the predictions of the first repetition for ``n_scatter`` test subjects.
    ``cols`` selects feature columns after simulating all of them (None = all)."""
    rng = np.random.default_rng(seed)
    rows, curves, coverage = [], {m: [] for m in METHODS}, []
    means = {m: [] for m in METHODS}
    scatter = None
    for r in range(reps):
        a_tr = sample_ages(kind, n_train, rng)
        X_tr = simulate_features(a_tr, rng, effect)
        a_te = rng.uniform(AGE_LO, AGE_HI, n_test)
        X_te = simulate_features(a_te, rng, effect)
        if cols is not None:
            X_tr, X_te = X_tr[:, cols], X_te[:, cols]

        ridge = RidgeLOO().fit(X_tr, a_tr)
        p_ridge = ridge.predict(X_te)
        p_calib = linear_calibration(ridge.loo_pred, a_tr)(p_ridge)

        ni = NormativeAgeInversion().fit(X_tr, a_tr)
        p_pm = ni.predict(X_te, prior="empirical", point="mean")
        p_ml, se = ni.predict(X_te, return_std=True)
        coverage.append(np.mean(np.abs(p_ml - a_te) <= 1.96 * se))
        multi = likelihood_multimodal(ni.log_likelihood(X_te))
        ni_extra = {
            "multimodal_19_30": np.mean(multi[a_te < 30]),
            "multimodal_all": np.mean(multi),
            "coverage_95": coverage[-1],
        }

        preds = dict(zip(METHODS, (p_ridge, p_calib, p_pm, p_ml)))
        for m, p in preds.items():
            extra = ni_extra if m == "NI ML (proposed)" else {}
            rows.append({"scenario": kind, "rep": r, "method": m, **metrics(p, a_te), **extra})
            curves[m].append(binned_bias(p, a_te))
            means[m].append(binned_mean(p, a_te))
        if r == 0:
            scatter = {"age": a_te[:n_scatter], **{m: p[:n_scatter] for m, p in preds.items()}}
    mean_curves = {m: np.mean(v, axis=0) for m, v in means.items()}  # m -> 2 x bins (true, predicted)
    return (
        rows,
        {m: np.mean(c, axis=0) for m, c in curves.items()},
        float(np.mean(coverage)),
        mean_curves,
        scatter,
    )


# ---------------------------------------------------------------------- SVG
COLORS = {"ridge": "#c0392b", "ridge+calib": "#e67e22", "NI posterior mean": "#7f8c8d", "NI ML (proposed)": "#1f6fb2"}


def svg_bias_plot(panels, path):
    """panels: list of (title, {method: bias per bin}). Draws mean bias vs age, one panel per scenario."""
    centers = 0.5 * (BINS[:-1] + BINS[1:])
    W, H, pad_l, pad_r, pad_t, pad_b = 420, 300, 55, 15, 35, 45
    ymax = max(np.max(np.abs(c)) for _, cs in panels for c in cs.values())
    ymax = np.ceil(ymax / 2.0) * 2.0
    total_w = W * len(panels)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{H + 60}" '
        f'font-family="Arial, sans-serif" font-size="12">',
        f'<rect width="{total_w}" height="{H + 60}" fill="white"/>',
    ]
    for k, (title, curves) in enumerate(panels):
        x0 = k * W

        def sx(v):
            return x0 + pad_l + (v - AGE_LO) / (AGE_HI - AGE_LO) * (W - pad_l - pad_r)

        def sy(v):
            return pad_t + (ymax - v) / (2 * ymax) * (H - pad_t - pad_b)

        out.append(f'<text x="{x0 + W / 2}" y="20" text-anchor="middle" font-size="13" font-weight="bold">{title}</text>')
        for v in np.arange(-ymax, ymax + 1e-9, 2.0):
            out.append(f'<line x1="{sx(AGE_LO)}" x2="{sx(AGE_HI)}" y1="{sy(v)}" y2="{sy(v)}" stroke="#e5e5e5"/>')
            out.append(f'<text x="{sx(AGE_LO) - 6}" y="{sy(v) + 4}" text-anchor="end" fill="#555">{v:g}</text>')
        out.append(f'<line x1="{sx(AGE_LO)}" x2="{sx(AGE_HI)}" y1="{sy(0)}" y2="{sy(0)}" stroke="#333"/>')
        for v in range(20, 81, 10):
            out.append(f'<text x="{sx(v)}" y="{H - pad_b + 16}" text-anchor="middle" fill="#555">{v}</text>')
        out.append(f'<text x="{x0 + (W + pad_l) / 2}" y="{H - 8}" text-anchor="middle">true age (years)</text>')
        out.append(
            f'<text x="{x0 + 14}" y="{(H - pad_b + pad_t) / 2}" text-anchor="middle" '
            f'transform="rotate(-90 {x0 + 14} {(H - pad_b + pad_t) / 2})">mean (predicted - true), years</text>'
        )
        for m, c in curves.items():
            pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(centers, c))
            width = 3 if "proposed" in m else 2
            out.append(f'<polyline points="{pts}" fill="none" stroke="{COLORS[m]}" stroke-width="{width}"/>')
    lx = 20
    for m in METHODS:
        out.append(f'<line x1="{lx}" x2="{lx + 22}" y1="{H + 30}" y2="{H + 30}" stroke="{COLORS[m]}" stroke-width="3"/>')
        out.append(f'<text x="{lx + 28}" y="{H + 34}">{m}</text>')
        lx += 40 + 7 * len(m)
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def svg_pred_vs_true(scatter, mean_panels, path, lim=(10.0, 90.0)):
    """2 x 2 figure of predicted versus true age.

    Top row: one repetition of the AHEAD-like scenario, individual test subjects, conventional regression (ridge)
    left and the proposed estimator right, each with its mean curve. Bottom row: mean predicted age per age bin,
    averaged over repetitions, all methods, one panel per scenario. The dashed diagonal is a perfect prediction.
    """
    W, H, pad_l, pad_r, pad_t, pad_b = 420, 400, 55, 20, 38, 48
    lo, hi = lim
    rows_h = 2 * H
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{2 * W}" height="{rows_h + 50}" '
        f'font-family="Arial, sans-serif" font-size="12">',
        f'<rect width="{2 * W}" height="{rows_h + 50}" fill="white"/>',
    ]

    def panel(k, title, lines, points=None, points_color=None):
        x0, y0 = (k % 2) * W, (k // 2) * H
        pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

        def sx(v):
            return x0 + pad_l + (v - lo) / (hi - lo) * pw

        def sy(v):
            return y0 + pad_t + (hi - v) / (hi - lo) * ph

        cid = f"clip{k}"
        out.append(f'<clipPath id="{cid}"><rect x="{sx(lo)}" y="{sy(hi)}" width="{pw}" height="{ph}"/></clipPath>')
        out.append(f'<text x="{x0 + (W + pad_l - pad_r) / 2}" y="{y0 + 22}" text-anchor="middle" '
                   f'font-size="13" font-weight="bold">{title}</text>')
        for v in range(int(lo), int(hi) + 1, 10):
            out.append(f'<line x1="{sx(lo)}" x2="{sx(hi)}" y1="{sy(v)}" y2="{sy(v)}" stroke="#ececec"/>')
            out.append(f'<line x1="{sx(v)}" x2="{sx(v)}" y1="{sy(lo)}" y2="{sy(hi)}" stroke="#ececec"/>')
            out.append(f'<text x="{sx(lo) - 6}" y="{sy(v) + 4}" text-anchor="end" fill="#555">{v}</text>')
            out.append(f'<text x="{sx(v)}" y="{sy(lo) + 16}" text-anchor="middle" fill="#555">{v}</text>')
        out.append(f'<rect x="{sx(lo)}" y="{sy(hi)}" width="{pw}" height="{ph}" fill="none" stroke="#999"/>')
        # Training age range, shaded lightly outside it.
        out.append(f'<rect x="{sx(lo)}" y="{sy(hi)}" width="{sx(AGE_LO) - sx(lo)}" height="{ph}" fill="#f6f6f6"/>')
        out.append(f'<rect x="{sx(AGE_HI)}" y="{sy(hi)}" width="{sx(hi) - sx(AGE_HI)}" height="{ph}" fill="#f6f6f6"/>')
        out.append(f'<g clip-path="url(#{cid})">')
        if points is not None:
            for a, p in zip(*points):
                out.append(f'<circle cx="{sx(a):.1f}" cy="{sy(p):.1f}" r="2.2" fill="{points_color}" '
                           f'fill-opacity="0.35"/>')
        out.append(f'<line x1="{sx(lo)}" y1="{sy(lo)}" x2="{sx(hi)}" y2="{sy(hi)}" stroke="#222" '
                   f'stroke-width="1.5" stroke-dasharray="6 4"/>')
        for xs, ys, color, width in lines:
            pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(xs, ys))
            out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}"/>')
        out.append("</g>")
        out.append(f'<text x="{x0 + (W + pad_l - pad_r) / 2}" y="{y0 + H - 12}" text-anchor="middle">'
                   f'true age (years)</text>')
        cy = y0 + (H - pad_b + pad_t) / 2
        out.append(f'<text x="{x0 + 16}" y="{cy}" text-anchor="middle" transform="rotate(-90 {x0 + 16} {cy})">'
                   f'predicted age (years)</text>')

    ahead_means = mean_panels[0][1]
    for k, (m, label) in enumerate((("ridge", "Conventional regression (ridge)"),
                                    ("NI ML (proposed)", "Normative inversion (ML, proposed)"))):
        xs, ys = ahead_means[m]
        panel(k, label + ", n = 84", [(xs, ys, COLORS[m], 3)], (scatter["age"], scatter[m]), COLORS[m])
    for k, (title, curves) in enumerate(mean_panels):
        lines = [(c[0], c[1], COLORS[m], 3 if "proposed" in m else 2) for m, c in curves.items()]
        panel(2 + k, "Mean per age bin: " + title, lines)

    lx, ly = 20, rows_h + 28
    out.append(f'<line x1="{lx}" x2="{lx + 22}" y1="{ly}" y2="{ly}" stroke="#222" stroke-width="1.5" '
               f'stroke-dasharray="6 4"/>')
    out.append(f'<text x="{lx + 28}" y="{ly + 4}">perfect prediction</text>')
    lx += 150
    for m in METHODS:
        out.append(f'<line x1="{lx}" x2="{lx + 22}" y1="{ly}" y2="{ly}" stroke="{COLORS[m]}" stroke-width="3"/>')
        out.append(f'<text x="{lx + 28}" y="{ly + 4}">{m}</text>')
        lx += 40 + 7 * len(m)
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--effect", type=float, default=3.0, help="scales all age effects (signal-to-noise)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results")
    ap.add_argument("--features", choices=sorted(FEATURE_SETS), default="all",
                    help="feature columns used by the estimators (all features are always simulated)")
    args = ap.parse_args()
    cols = feature_columns(args.features)
    os.makedirs(args.out, exist_ok=True)

    scenarios = [("ahead", 84, "AHEAD-like training set (n = 84)"), ("abrim", 293, "ABRIM-like training set (n = 293)")]
    all_rows, panels, cov, mean_panels, scatters = [], [], {}, [], []
    t0 = time.time()
    for i, (kind, n, title) in enumerate(scenarios):
        rows, curves, coverage, means, scatter = run_scenario(
            kind, n, args.reps, args.n_test, args.effect, args.seed + i, cols=None if args.features == "all" else cols
        )
        all_rows += rows
        panels.append((title, curves))
        mean_panels.append((title, means))
        scatters.append(scatter)
        cov[kind] = coverage

    keys = ["MAE", "slope", "bias_19_30", "bias_65_80", "MAE_19_30", "MAE_65_80", "SD_err_19_30",
            "frac_err_gt15_19_30", "multimodal_19_30", "multimodal_all", "coverage_95"]
    summary = []
    for kind, n, _ in scenarios:
        for m in METHODS:
            sel = [r for r in all_rows if r["scenario"] == kind and r["method"] == m]
            row = {"scenario": kind, "n_train": n, "feature_set": args.features, "method": m}
            for k in keys:
                v = np.array([r.get(k, np.nan) for r in sel])
                if np.all(np.isnan(v)):
                    row[k] = row[k + "_sd"] = np.nan
                    continue
                row[k] = v.mean()
                row[k + "_sd"] = v.std(ddof=1)
            summary.append(row)

    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in summary)
    with open(os.path.join(args.out, "bias_by_age.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "method"] + [f"{lo:.0f}-{lo + 5:.0f}" for lo in BINS[:-1]])
        for (kind, _, _), (_, curves) in zip(scenarios, panels):
            for m, c in curves.items():
                w.writerow([kind, m] + [f"{v:.3f}" for v in c])
    svg_bias_plot(panels, os.path.join(args.out, "bias_by_age.svg"))
    svg_pred_vs_true(scatters[0], mean_panels, os.path.join(args.out, "predicted_vs_true.svg"))
    with open(os.path.join(args.out, "predicted_vs_true.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "method", "mean_true_age", "mean_predicted_age"])
        for (kind, _, _), (_, means) in zip(scenarios, mean_panels):
            for m, (xs, ys) in means.items():
                w.writerows([kind, m, f"{a:.2f}", f"{b:.2f}"] for a, b in zip(xs, ys))

    print(f"{args.reps} repetitions per scenario, {args.n_test} test subjects each, {time.time() - t0:.0f} s")
    print(f"features ({args.features}): " + ", ".join(FEATURES[j][0] for j in cols) + "\n")
    hdr = (f"{'scenario':8s} {'method':20s} {'MAE':>11s} {'slope':>12s} {'bias 19-30':>11s} {'bias 65-80':>11s}"
           f" {'SD 19-30':>9s} {'|e|>15 19-30':>13s}")
    print(hdr)
    print("-" * len(hdr))
    for r in summary:
        print(
            f"{r['scenario']:8s} {r['method']:20s} {r['MAE']:5.2f} +/-{r['MAE_sd']:4.2f} "
            f"{r['slope']:6.3f} +/-{r['slope_sd']:5.3f} {r['bias_19_30']:+11.2f} {r['bias_65_80']:+11.2f}"
            f" {r['SD_err_19_30']:9.2f} {r['frac_err_gt15_19_30']:13.3f}"
        )
    print("\nCoverage of NI ML 95% intervals (estimate +/- 1.96 SE): "
          + ", ".join(f"{k} {v:.3f}" for k, v in cov.items()))
    print("NI ML multimodal log-likelihood (>1 local max within 3 log-units), fraction 19-30 / all: "
          + ", ".join(f"{r['scenario']} {r['multimodal_19_30']:.3f} / {r['multimodal_all']:.3f}"
                      for r in summary if r["method"] == "NI ML (proposed)"))


if __name__ == "__main__":
    main()
