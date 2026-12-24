"""Per-subject posterior of age under normative inversion, and how well its intervals are calibrated.

For one simulated AHEAD-like training set (n = 84) the normative model is fitted, then for a large test set the
log-likelihood over the age grid is normalised into a posterior per subject:

- flat prior (the proposed estimator): posterior is proportional to the likelihood p(x | t)
- empirical prior: posterior is proportional to p(x | t) times the training age density (what an MSE model targets)

Per subject this gives the mode (point estimate), a 95% highest-density region (HDR, can be two pieces when the
likelihood is two-peaked) and the Gaussian interval mode +/- 1.96 SE from the observed information. Coverage of
both interval types is checked over the test set, per age bin.

Usage (from this folder):
    python posterior_single_subject.py [--features all] [--seed 7] [--out results/posterior]

Writes <out>/posterior_examples.svg (6 example subjects), <out>/interval_calibration.csv and prints the summary.
"""

import argparse
import csv
import os

import numpy as np

from normative_inversion import NormativeAgeInversion
from simulate_regression_to_mean import (
    AGE_HI,
    AGE_LO,
    RidgeLOO,
    feature_columns,
    likelihood_multimodal,
    sample_ages,
    simulate_features,
)

LEVEL = 0.95
CAL_BINS = np.array([19, 30, 40, 50, 60, 70, 80], dtype=float)


def normalise(logpost, step):
    p = np.exp(logpost - logpost.max(axis=1, keepdims=True))
    return p / (p.sum(axis=1, keepdims=True) * step)  # density per year


def hdr_mask(dens, level=LEVEL):
    """Boolean mask over the grid, per subject: the smallest set of grid points holding ``level`` of the mass."""
    order = np.argsort(-dens, axis=1)
    sorted_d = np.take_along_axis(dens, order, axis=1)
    cum = np.cumsum(sorted_d, axis=1) / sorted_d.sum(axis=1, keepdims=True)
    keep_sorted = cum - sorted_d / sorted_d.sum(axis=1, keepdims=True) < level
    mask = np.zeros_like(keep_sorted)
    np.put_along_axis(mask, order, keep_sorted, axis=1)
    return mask


def segments(grid, mask_row):
    """Contiguous [start, end] pieces of a mask on the grid."""
    out, start = [], None
    for g, m in zip(grid, mask_row):
        if m and start is None:
            start = g
        if not m and start is not None:
            out.append((start, prev))
            start = None
        prev = g
    if start is not None:
        out.append((start, prev))
    return out


def contains(grid, mask, ages, step):
    idx = np.clip(np.round((ages - grid[0]) / step).astype(int), 0, grid.size - 1)
    return mask[np.arange(ages.size), idx]


# ------------------------------------------------------------------ plot
def svg_examples(examples, grid, path, lo=9.0, hi=90.0):
    cols, rows = 3, 2
    W, H, pad_l, pad_r, pad_t, pad_b = 330, 250, 40, 16, 52, 40
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    legend_h = 46
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{cols * W}" height="{rows * H + legend_h}" '
        f'font-family="Arial, sans-serif" font-size="12">',
        f'<rect width="{cols * W}" height="{rows * H + legend_h}" fill="white"/>',
    ]
    ML, PRIOR, RIDGE, TRUE = "#1F4E8C", "#86AEDD", "#B04A18", "#16202E"
    for k, ex in enumerate(examples):
        x0, y0 = (k % cols) * W, (k // cols) * H
        ymax = 1.12 * max(ex["flat"].max(), ex["emp"].max())

        def sx(v):
            return x0 + pad_l + (v - lo) / (hi - lo) * pw

        def sy(v):
            return y0 + pad_t + ph - v / ymax * ph

        out.append(f'<text x="{x0 + pad_l}" y="{y0 + 18}" font-size="13" font-weight="bold">{ex["title"]}</text>')
        hdr_txt = " ∪ ".join(f"{a:.0f}–{b:.0f}" for a, b in ex["hdr"])
        out.append(f'<text x="{x0 + pad_l}" y="{y0 + 36}" fill="#444">mode {ex["mode"]:.1f}, SD {ex["sd"]:.1f}; '
                   f'95% HDR {hdr_txt}</text>')
        # Training range.
        out.append(f'<rect x="{sx(lo)}" y="{y0 + pad_t}" width="{sx(AGE_LO) - sx(lo)}" height="{ph}" fill="#f4f4f4"/>')
        out.append(f'<rect x="{sx(AGE_HI)}" y="{y0 + pad_t}" width="{sx(hi) - sx(AGE_HI)}" height="{ph}" fill="#f4f4f4"/>')
        for v in range(10, 91, 10):
            out.append(f'<line x1="{sx(v)}" x2="{sx(v)}" y1="{y0 + pad_t}" y2="{y0 + pad_t + ph}" stroke="#ececec"/>')
            out.append(f'<text x="{sx(v)}" y="{y0 + pad_t + ph + 15}" text-anchor="middle" fill="#555">{v}</text>')
        sel = (grid >= lo) & (grid <= hi)
        g = grid[sel]
        # HDR shading under the flat posterior.
        for a, b in ex["hdr"]:
            m = sel & (grid >= a) & (grid <= b)
            pts = " ".join(f"{sx(t):.1f},{sy(d):.1f}" for t, d in zip(grid[m], ex["flat"][m]))
            out.append(f'<polygon points="{sx(grid[m][0]):.1f},{sy(0):.1f} {pts} {sx(grid[m][-1]):.1f},{sy(0):.1f}" '
                       f'fill="{ML}" fill-opacity="0.18"/>')
        for key, col, wdt, dash in (("emp", PRIOR, 2, "5 3"), ("flat", ML, 2.5, "")):
            pts = " ".join(f"{sx(t):.1f},{sy(d):.1f}" for t, d in zip(g, ex[key][sel]))
            da = f' stroke-dasharray="{dash}"' if dash else ""
            out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{wdt}"{da}/>')
        out.append(f'<line x1="{sx(ex["true"])}" x2="{sx(ex["true"])}" y1="{y0 + pad_t}" y2="{y0 + pad_t + ph}" '
                   f'stroke="{TRUE}" stroke-width="1.5"/>')
        out.append(f'<path d="M{sx(ex["ridge"]):.1f},{y0 + pad_t + ph} l-6,10 h12 z" fill="{RIDGE}"/>')
        out.append(f'<line x1="{sx(lo)}" x2="{sx(hi)}" y1="{y0 + pad_t + ph}" y2="{y0 + pad_t + ph}" stroke="#999"/>')
    out.append(f'<text x="{cols * W / 2}" y="{rows * H + 4}" text-anchor="middle" fill="#333">age (years)</text>')
    ly = rows * H + 30
    items = [
        (f'<line x1="0" x2="26" y1="-4" y2="-4" stroke="{ML}" stroke-width="2.5"/>', "posterior, flat prior (proposed)"),
        (f'<rect x="0" y="-11" width="26" height="12" fill="{ML}" fill-opacity="0.18"/>', "95% HDR"),
        (f'<line x1="0" x2="26" y1="-4" y2="-4" stroke="{PRIOR}" stroke-width="2" stroke-dasharray="5 3"/>',
         "posterior, training-age prior"),
        (f'<line x1="13" x2="13" y1="-12" y2="4" stroke="{TRUE}" stroke-width="1.5"/>', "true age"),
        (f'<path d="M13,-8 l-6,10 h12 z" fill="{RIDGE}"/>', "ridge prediction"),
    ]
    x = 30
    for sym, lab in items:
        out.append(f'<g transform="translate({x},{ly})">{sym}<text x="32" y="0">{lab}</text></g>')
        x += 40 + 7 * len(lab)
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def svg_slide(examples, grid, path, lo=9.0, hi=90.0):
    """2 x 2 panels with large text for a 1920 x 1080 slide (legend goes in the slide HTML). Inter font, no
    background, so it can be inlined in the deck."""
    cols, rows = 2, 2
    W, H, pad_l, pad_r, pad_t, pad_b = 540, 300, 16, 16, 74, 44
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    ML, PRIOR, RIDGE, TRUE = "#1F4E8C", "#86AEDD", "#B04A18", "#16202E"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {cols * W} {rows * H}" width="{cols * W}" '
           f'height="{rows * H}" font-family="Inter, Arial, sans-serif" font-size="22">']
    for k, ex in enumerate(examples):
        x0, y0 = (k % cols) * W, (k // cols) * H
        ymax = 1.1 * max(ex["flat"].max(), ex["emp"].max())

        def sx(v):
            return x0 + pad_l + (v - lo) / (hi - lo) * pw

        def sy(v):
            return y0 + pad_t + ph - v / ymax * ph

        hdr_txt = " and ".join(f"{a:.0f}–{b:.0f}" for a, b in ex["hdr"])
        out.append(f'<text x="{x0 + pad_l}" y="{y0 + 28}" font-weight="600" fill="{TRUE}">{ex["title"]}</text>')
        out.append(f'<text x="{x0 + pad_l}" y="{y0 + 58}" fill="#4A5363">estimate {ex["mode"]:.0f}; '
                   f'95% interval {hdr_txt}</text>')
        out.append(f'<rect x="{sx(lo)}" y="{y0 + pad_t}" width="{sx(AGE_LO) - sx(lo)}" height="{ph}" fill="#EAE6DA"/>')
        out.append(f'<rect x="{sx(AGE_HI)}" y="{y0 + pad_t}" width="{sx(hi) - sx(AGE_HI)}" height="{ph}" fill="#EAE6DA"/>')
        for v in range(20, 81, 20):
            out.append(f'<text x="{sx(v)}" y="{y0 + pad_t + ph + 30}" text-anchor="middle" fill="#4A5363">{v}</text>')
        thin = np.arange(grid.size) % 4 == 0  # 0.4-year spacing is plenty at slide size
        sel = (grid >= lo) & (grid <= hi) & thin
        g = grid[sel]
        for a, b in ex["hdr"]:
            m = (grid >= lo) & (grid <= hi) & (grid >= a) & (grid <= b)
            m &= thin | (grid == grid[m][0]) | (grid == grid[m][-1])
            pts = " ".join(f"{sx(t):.1f},{sy(d):.1f}" for t, d in zip(grid[m], ex["flat"][m]))
            out.append(f'<polygon points="{sx(grid[m][0]):.1f},{sy(0):.1f} {pts} {sx(grid[m][-1]):.1f},{sy(0):.1f}" '
                       f'fill="{ML}" fill-opacity="0.2"/>')
        for key, col, wdt, dash in (("emp", PRIOR, 3, "8 5"), ("flat", ML, 4, "")):
            pts = " ".join(f"{sx(t):.1f},{sy(d):.1f}" for t, d in zip(g, ex[key][sel]))
            da = f' stroke-dasharray="{dash}"' if dash else ""
            out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{wdt}"{da}/>')
        out.append(f'<line x1="{sx(ex["true"])}" x2="{sx(ex["true"])}" y1="{y0 + pad_t}" y2="{y0 + pad_t + ph}" '
                   f'stroke="{TRUE}" stroke-width="2.5"/>')
        out.append(f'<path d="M{sx(ex["ridge"]):.1f},{y0 + pad_t + ph - 16} l-9,16 h18 z" fill="{RIDGE}"/>')
        out.append(f'<line x1="{sx(lo)}" x2="{sx(hi)}" y1="{y0 + pad_t + ph}" y2="{y0 + pad_t + ph}" stroke="#8A877F" '
                   f'stroke-width="1.5"/>')
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="all", choices=["all", "r1", "r1_r2s"])
    ap.add_argument("--effect", type=float, default=3.0)
    ap.add_argument("--n-train", type=int, default=84)
    ap.add_argument("--n-test", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="B > 0: average the posterior over B bootstrap refits of the normative model, so that the "
                         "uncertainty of the fitted curves (small training set) enters the per-subject interval")
    ap.add_argument("--out", default=os.path.join("results", "posterior"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    cols = feature_columns(args.features)
    a_tr = sample_ages("ahead", args.n_train, rng)
    X_tr = simulate_features(a_tr, rng, args.effect)[:, cols]
    a_te = rng.uniform(AGE_LO, AGE_HI, args.n_test)
    X_te = simulate_features(a_te, rng, args.effect)[:, cols]

    ni = NormativeAgeInversion().fit(X_tr, a_tr)
    ridge = RidgeLOO().fit(X_tr, a_tr)
    grid, step = ni.grid_, ni.step
    ll = ni.log_likelihood(X_te)
    flat = normalise(ll, step)
    emp = normalise(ll + ni._log_prior("empirical")[None, :], step)
    if args.bootstrap > 0:
        # Predictive posterior: mixture of the flat-prior posteriors of B bootstrap refits, on the same grid.
        acc = np.zeros_like(flat)
        for _ in range(args.bootstrap):
            bi = rng.integers(0, a_tr.size, a_tr.size)
            nb = NormativeAgeInversion().fit(X_tr[bi], a_tr[bi])
            llb = nb.log_likelihood(X_te)
            llb = np.stack([np.interp(grid, nb.grid_, r) for r in llb])  # bootstrap grid can differ slightly
            acc += normalise(llb, step)
        flat = acc / args.bootstrap
    mode, se = ni.predict(X_te, prior="flat", point="mode", return_std=True)
    r_pred = ridge.predict(X_te)
    if args.bootstrap > 0:
        mode = grid[np.argmax(flat, axis=1)]
    mask = hdr_mask(flat)
    in_hdr = contains(grid, mask, a_te, step)
    in_se = np.abs(a_te - mode) <= 1.96 * se
    width_hdr = mask.sum(axis=1) * step
    multi = likelihood_multimodal(ll)

    # Calibration table per age bin.
    rows = []
    idx = np.clip(np.digitize(a_te, CAL_BINS) - 1, 0, CAL_BINS.size - 2)
    for k in range(CAL_BINS.size - 1):
        m = idx == k
        rows.append({
            "age_bin": f"{CAL_BINS[k]:.0f}-{CAL_BINS[k + 1]:.0f}",
            "n": int(m.sum()),
            "coverage_hdr95": round(float(in_hdr[m].mean()), 3),
            "coverage_se95": round(float(in_se[m].mean()), 3),
            "median_hdr_width": round(float(np.median(width_hdr[m])), 1),
            "median_2x1.96se": round(float(np.median(2 * 1.96 * se[m])), 1),
            "frac_multimodal": round(float(multi[m].mean()), 3),
        })
    rows.append({
        "age_bin": "all", "n": int(a_te.size),
        "coverage_hdr95": round(float(in_hdr.mean()), 3),
        "coverage_se95": round(float(in_se.mean()), 3),
        "median_hdr_width": round(float(np.median(width_hdr)), 1),
        "median_2x1.96se": round(float(np.median(2 * 1.96 * se)), 1),
        "frac_multimodal": round(float(multi.mean()), 3),
    })
    with open(os.path.join(args.out, "interval_calibration.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # Does the predicted uncertainty track the actual error? Spearman-like check via binned SE.
    q = np.quantile(se, [0, 0.25, 0.5, 0.75, 1.0])
    se_bins = []
    for k in range(4):
        m = (se >= q[k]) & (se <= q[k + 1])
        se_bins.append((float(np.median(se[m])), float(np.sqrt(np.mean((mode[m] - a_te[m]) ** 2)))))

    # Example subjects: typical ones at five ages, plus a two-peaked one.
    examples = []
    for t in (23.0, 35.0, 50.0, 65.0, 76.0):
        near = np.argsort(np.abs(a_te - t))[:40]
        near = near[~multi[near]]
        j = near[np.argmin(np.abs(np.abs(mode[near] - a_te[near]) - np.median(np.abs(mode[near] - a_te[near]))))]
        examples.append(j)
    cand = np.where(multi & (a_te < 35))[0]
    if cand.size:
        examples.append(cand[np.argmax(np.abs(mode[cand] - a_te[cand]))])
    ex_data = []
    for n, j in enumerate(examples):
        title = f"True age {a_te[j]:.0f}" + (" (two-peaked likelihood)" if multi[j] else "")
        ex_data.append({
            "title": title, "true": a_te[j], "mode": mode[j], "se": se[j], "ridge": r_pred[j],
            "sd": float(np.sqrt(max(np.sum(flat[j] * grid**2) * step - (np.sum(flat[j] * grid) * step) ** 2, 0.0))),
            "flat": flat[j], "emp": emp[j], "hdr": segments(grid, mask[j]),
        })
    svg_examples(ex_data, grid, os.path.join(args.out, "posterior_examples.svg"))
    slide_ex = [e for e in ex_data if round(e["true"]) in (35, 65, 76)] + [e for e in ex_data if "two-peaked" in e["title"]]
    for e in slide_ex:
        e["title"] = e["title"].replace(" (two-peaked likelihood)", ", two peaks")
    svg_slide(slide_ex, grid, os.path.join(args.out, "posterior_slide.svg"))

    print(f"features: {args.features}; train n = {args.n_train} (AHEAD-like); test n = {args.n_test}; "
          f"bootstrap B = {args.bootstrap}\n")
    print(f"{'age':>7} {'n':>5} {'cov HDR':>8} {'cov SE':>7} {'HDR w':>6} {'SE w':>6} {'multi':>6}")
    for r in rows:
        print(f"{r['age_bin']:>7} {r['n']:>5} {r['coverage_hdr95']:>8.3f} {r['coverage_se95']:>7.3f} "
              f"{r['median_hdr_width']:>6.1f} {r['median_2x1.96se']:>6.1f} {r['frac_multimodal']:>6.3f}")
    print("\nSE quartile: median SE vs actual RMS error of the mode")
    for s, e in se_bins:
        print(f"  SE {s:5.1f}  ->  RMSE {e:5.1f}")
    print("\nexamples:")
    for e in ex_data:
        hdr = " u ".join(f"{a:.1f}-{b:.1f}" for a, b in e["hdr"])
        print(f"  true {e['true']:5.1f}  mode {e['mode']:5.1f} +/- {e['se']:4.1f}  HDR {hdr:<22} ridge {e['ridge']:5.1f}")


if __name__ == "__main__":
    main()
