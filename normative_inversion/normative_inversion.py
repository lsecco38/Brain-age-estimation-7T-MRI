"""Brain age by inversion of a normative model, as an alternative to regressing age on features.

Regression of age on noisy features (ridge, CNN with an MSE loss, ...) estimates E[age | x]. That estimate is pulled
towards the mean of the training ages: young subjects are over-estimated and old subjects under-estimated
(slope of predicted on true age below 1).

Here the direction is reversed. On training controls a normative model of the features given age is fitted,

    x = mu(t) + eps,   eps ~ N(0, Sigma(t)),   Sigma(t) = D(t) R D(t),

with ``mu`` a natural cubic regression spline per feature (few degrees of freedom), ``D(t)`` the per-feature noise SD (constant or linear in age) and ``R`` a
shrunk correlation matrix of the standardised residuals. A new subject's age is the value of ``t`` that maximises the
likelihood of its features (flat prior on age), found on a grid. To first order the estimate weighs every feature by
``Sigma(t)^-1 dmu/dt``: features count by how fast they change with age relative to their noise.

The maximum-likelihood estimate is approximately unbiased given true age (slope close to 1), at the cost of a larger
variance than the posterior mean. Where the features hardly change with age (e.g. an iron plateau), the per-subject
standard error, from the observed information, is large instead of the estimate being pulled to the mean.

The mean curves must be smooth. Wiggly curves (e.g. a smoothing spline with the penalty chosen by generalised
cross-validation at n of about 100) create spurious local maxima in the likelihood and a far too sharp likelihood, so
standard errors become too small and young subjects are pulled upwards. The default of 3 degrees of freedom per
feature covers linear, inverted-U, saturating and accelerating trajectories.

For comparison, ``predict(..., prior="empirical", point="mean")`` returns the posterior mean under the training age
distribution, which reproduces the regression-to-the-mean behaviour of ordinary regression.

Only numpy and scipy are needed.
"""

from typing import Optional, Tuple, Union

import numpy as np
from scipy.interpolate import make_smoothing_spline

__all__ = ["NormativeAgeInversion", "NaturalSplineCurve", "SmoothCurve", "ledoit_wolf_correlation"]

_ABS_NORMAL_MEAN = np.sqrt(2.0 / np.pi)  # E|z| for z ~ N(0, 1)


class NaturalSplineCurve:
    """Least-squares natural cubic spline of y on x with ``df`` degrees of freedom (intercept included).

    Knots at evenly spaced quantiles of x, boundary knots at the minimum and maximum; beyond them the curve is linear
    by construction. Basis as in Hastie, Tibshirani & Friedman, Elements of Statistical Learning, eq. 5.4-5.5.
    ``df=2`` is a straight line.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, df: int = 4):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if df < 2:
            raise ValueError("df must be at least 2.")
        if np.unique(x).size < df + 1:
            raise ValueError("Too few distinct x values for the requested df.")
        self.df = int(df)
        self.center, self.scale = float(np.median(x)), float(max(np.ptp(x), 1e-12))
        u = (x - self.center) / self.scale
        self.knots = np.quantile(u, np.linspace(0.0, 1.0, self.df)) if self.df > 2 else np.array([])
        B = self._basis(u)
        self.coef, *_ = np.linalg.lstsq(B, y, rcond=None)
        self.lo, self.hi = float(x.min()), float(x.max())

    def _basis(self, u: np.ndarray, deriv: bool = False) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        cols = [np.zeros_like(u) if deriv else np.ones_like(u), np.ones_like(u) if deriv else u]
        k = self.knots
        if k.size > 2:
            K = k.size

            def d(j):
                pos_j, pos_K = np.maximum(u - k[j], 0.0), np.maximum(u - k[K - 1], 0.0)
                if deriv:
                    return 3.0 * (pos_j**2 - pos_K**2) / (k[K - 1] - k[j])
                return (pos_j**3 - pos_K**3) / (k[K - 1] - k[j])

            d_last = d(K - 2)
            cols += [d(j) - d_last for j in range(K - 2)]
        return np.stack(cols, axis=-1)

    def __call__(self, t: np.ndarray) -> np.ndarray:
        return self._basis((np.asarray(t, dtype=float) - self.center) / self.scale) @ self.coef

    def derivative(self, t: np.ndarray) -> np.ndarray:
        u = (np.asarray(t, dtype=float) - self.center) / self.scale
        return self._basis(u, deriv=True) @ self.coef / self.scale


class SmoothCurve:
    """Smoothing spline of y on x with linear extrapolation outside the range of x.

    Repeated x values are averaged (weighted by their count) because the spline needs strictly increasing x. The
    smoothing parameter is chosen by generalised cross-validation unless ``lam`` is given.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, lam: Optional[float] = None):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        xu, inverse = np.unique(x, return_inverse=True)
        if xu.size < 5:
            raise ValueError("SmoothCurve needs at least 5 distinct x values.")
        counts = np.bincount(inverse).astype(float)
        means = np.bincount(inverse, weights=y) / counts
        self.spline = make_smoothing_spline(xu, means, w=counts, lam=lam)
        self.dspline = self.spline.derivative()
        self.lo, self.hi = float(xu[0]), float(xu[-1])
        self._v_lo, self._v_hi = float(self.spline(self.lo)), float(self.spline(self.hi))
        self._s_lo, self._s_hi = float(self.dspline(self.lo)), float(self.dspline(self.hi))

    def __call__(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        out = self.spline(np.clip(t, self.lo, self.hi))
        out = np.where(t < self.lo, self._v_lo + self._s_lo * (t - self.lo), out)
        return np.where(t > self.hi, self._v_hi + self._s_hi * (t - self.hi), out)

    def derivative(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        out = self.dspline(np.clip(t, self.lo, self.hi))
        out = np.where(t < self.lo, self._s_lo, out)
        return np.where(t > self.hi, self._s_hi, out)


def ledoit_wolf_correlation(z: np.ndarray, shrinkage: Union[str, float] = "ledoit-wolf") -> Tuple[np.ndarray, float]:
    """Correlation matrix of the columns of ``z`` (n x p), shrunk towards the identity.

    ``shrinkage="ledoit-wolf"`` uses the analytical Ledoit-Wolf (2004) intensity; a float in [0, 1] fixes it.
    Returns the correlation matrix and the shrinkage intensity used.
    """
    z = np.asarray(z, dtype=float)
    n, p = z.shape
    zc = z - z.mean(axis=0)
    zc = zc / np.maximum(zc.std(axis=0), 1e-12)
    s = zc.T @ zc / n
    if p == 1:
        return np.ones((1, 1)), 0.0
    if shrinkage == "ledoit-wolf":
        mu = np.trace(s) / p
        d2 = np.sum((s - mu * np.eye(p)) ** 2) / p
        b2_bar = sum(np.sum((np.outer(row, row) - s) ** 2) for row in zc) / p / n**2
        b2 = min(b2_bar, d2)
        delta = float(b2 / d2) if d2 > 0 else 1.0
    else:
        delta = float(shrinkage)
        if not 0.0 <= delta <= 1.0:
            raise ValueError("shrinkage must be 'ledoit-wolf' or a float in [0, 1].")
    r = delta * np.eye(p) + (1.0 - delta) * s
    d = np.sqrt(np.diag(r))
    return r / np.outer(d, d), delta


class NormativeAgeInversion:
    """Estimate age by maximising the likelihood of the features under a normative model fitted on controls.

    Parameters
    ----------
    margin : float
        Years beyond the training age range that the search grid extends (mu is extrapolated linearly there). A margin
        of 0 truncates the estimates to the training range, which itself causes an inward bias at the extremes.
    step : float
        Grid step in years.
    variance_model : {"linear", "constant"}
        Per-feature noise SD as a linear function of age (clipped below) or constant.
    shrinkage : "ledoit-wolf" or float
        Shrinkage of the residual correlation matrix towards the identity. 1.0 gives independent features.
    df : int or None
        Degrees of freedom of the natural-spline mean curve per feature (default 3; on real data choose it by
        cross-validated likelihood of the features). ``None`` uses a smoothing spline with penalty ``lam`` instead.
    lam : float, optional
        Only with ``df=None``: smoothing-spline penalty (ages in years); ``None`` chooses it by generalised
        cross-validation, which tends to under-smooth at n of about 100 (see the module docstring).
    """

    def __init__(
        self,
        margin: float = 10.0,
        step: float = 0.1,
        variance_model: str = "linear",
        shrinkage: Union[str, float] = "ledoit-wolf",
        df: Optional[int] = 3,
        lam: Optional[float] = None,
    ):
        if variance_model not in ("linear", "constant"):
            raise ValueError("variance_model must be 'linear' or 'constant'.")
        self.margin = float(margin)
        self.step = float(step)
        self.variance_model = variance_model
        self.shrinkage = shrinkage
        self.df = df
        self.lam = lam

    # ------------------------------------------------------------------ fitting
    def fit(self, X: np.ndarray, age: np.ndarray) -> "NormativeAgeInversion":
        X = np.atleast_2d(np.asarray(X, dtype=float))
        age = np.asarray(age, dtype=float).ravel()
        if X.shape[0] != age.size:
            raise ValueError("X and age must have the same number of subjects.")
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(age))):
            raise ValueError("X and age must be finite; impute or drop missing values first.")
        n, p = X.shape
        self.n_features_ = p
        self.x_mean_ = X.mean(axis=0)
        self.x_scale_ = np.maximum(X.std(axis=0), 1e-12)
        Xs = (X - self.x_mean_) / self.x_scale_

        if self.df is None:
            self.mean_curves_ = [SmoothCurve(age, Xs[:, j], lam=self.lam) for j in range(p)]
        else:
            self.mean_curves_ = [NaturalSplineCurve(age, Xs[:, j], df=self.df) for j in range(p)]
        resid = Xs - self._mu(age)

        # Noise SD per feature: E|r| = sd * sqrt(2/pi), fitted constant or linear in age by least squares.
        abs_r = np.abs(resid) / _ABS_NORMAL_MEAN
        self.age_lo_, self.age_hi_ = float(age.min()), float(age.max())
        if self.variance_model == "linear":
            A = np.column_stack([np.ones(n), age - age.mean()])
            coef, *_ = np.linalg.lstsq(A, abs_r, rcond=None)
            self.sd_coef_ = coef  # 2 x p
            self.sd_center_ = float(age.mean())
        else:
            self.sd_coef_ = np.vstack([abs_r.mean(axis=0), np.zeros(p)])
            self.sd_center_ = 0.0
        self.sd_floor_ = 0.25 * np.median(abs_r, axis=0) + 1e-6

        z = resid / self._sd(age)
        self.corr_, self.shrinkage_ = ledoit_wolf_correlation(z, self.shrinkage)
        self.chol_ = np.linalg.cholesky(self.corr_)

        self.train_age_ = age.copy()
        self.grid_ = np.arange(self.age_lo_ - self.margin, self.age_hi_ + self.margin + 1e-9, self.step)
        self._mu_grid = self._mu(self.grid_)
        self._sd_grid = self._sd(self.grid_)
        return self

    def _mu(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return np.stack([c(t) for c in self.mean_curves_], axis=-1)

    def _dmu(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return np.stack([c.derivative(t) for c in self.mean_curves_], axis=-1)

    def _sd(self, t: np.ndarray) -> np.ndarray:
        # Constant outside the training range: no extrapolation of the noise model.
        t = np.clip(np.asarray(t, dtype=float), self.age_lo_, self.age_hi_)
        sd = self.sd_coef_[0] + np.multiply.outer(t - self.sd_center_, self.sd_coef_[1])
        return np.maximum(sd, self.sd_floor_)

    # --------------------------------------------------------------- inference
    def _standardise(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.n_features_:
            raise ValueError(f"Expected {self.n_features_} features, got {X.shape[1]}.")
        return (X - self.x_mean_) / self.x_scale_

    def _loglik(self, Xs: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
        """Log-likelihood (up to a constant) of standardised features Xs (N x p) at ages with mu, sd (G x p)."""
        z = (Xs[:, None, :] - mu[None, :, :]) / sd[None, :, :]  # N x G x p
        w = np.linalg.solve(self.chol_, z.reshape(-1, self.n_features_).T).T.reshape(z.shape)
        return -0.5 * np.sum(w**2, axis=-1) - np.sum(np.log(sd), axis=-1)[None, :]

    def log_likelihood(self, X: np.ndarray, chunk: int = 256) -> np.ndarray:
        """Log-likelihood of every subject (rows) at every grid age (columns, ``self.grid_``)."""
        Xs = self._standardise(X)
        out = np.empty((Xs.shape[0], self.grid_.size))
        for i in range(0, Xs.shape[0], chunk):
            out[i : i + chunk] = self._loglik(Xs[i : i + chunk], self._mu_grid, self._sd_grid)
        return out

    def _log_prior(self, prior: str) -> np.ndarray:
        if prior == "flat":
            return np.zeros(self.grid_.size)
        if prior == "empirical":
            a = self.train_age_
            bw = 1.06 * a.std() * a.size ** (-0.2)  # Silverman's rule
            dens = np.exp(-0.5 * ((self.grid_[:, None] - a[None, :]) / bw) ** 2).sum(axis=1)
            return np.log(dens + 1e-300)
        raise ValueError("prior must be 'flat' or 'empirical'.")

    def predict(
        self, X: np.ndarray, prior: str = "flat", point: str = "mode", return_std: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Estimate age.

        ``prior="flat", point="mode"`` (default) is the maximum-likelihood estimate. ``point="mean"`` gives the
        posterior mean on the grid. With ``return_std=True`` also returns a standard error: from the observed
        information at the estimate for ``point="mode"`` (inf where the likelihood is flat), and the posterior SD for
        ``point="mean"``.
        """
        if point not in ("mode", "mean"):
            raise ValueError("point must be 'mode' or 'mean'.")
        logpost = self.log_likelihood(X) + self._log_prior(prior)[None, :]
        if point == "mode":
            idx = np.argmax(logpost, axis=1)
            est = self._refine_mode(logpost, idx)
            if not return_std:
                return est
            return est, self._observed_info_se(X, est, prior)
        post = np.exp(logpost - logpost.max(axis=1, keepdims=True))
        post /= post.sum(axis=1, keepdims=True)
        est = post @ self.grid_
        if not return_std:
            return est
        var = post @ self.grid_**2 - est**2
        return est, np.sqrt(np.maximum(var, 0.0))

    def _refine_mode(self, logpost: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Parabolic interpolation around the grid maximum (sub-step accuracy)."""
        g = self.grid_
        est = g[idx].astype(float)
        inner = (idx > 0) & (idx < g.size - 1)
        rows = np.nonzero(inner)[0]
        if rows.size:
            i = idx[rows]
            y0, y1, y2 = logpost[rows, i - 1], logpost[rows, i], logpost[rows, i + 1]
            denom = y0 - 2.0 * y1 + y2
            shift = np.where(denom < 0, 0.5 * (y0 - y2) / np.where(denom < 0, denom, -1.0), 0.0)
            est[rows] = g[i] + np.clip(shift, -0.5, 0.5) * self.step
        return est

    def _observed_info_se(self, X: np.ndarray, est: np.ndarray, prior: str, h: float = 0.5) -> np.ndarray:
        Xs = self._standardise(X)
        n = Xs.shape[0]
        ll = np.empty((n, 3))
        for k, dt in enumerate((-h, 0.0, h)):
            t = est + dt
            mu, sd = self._mu(t), self._sd(t)  # n x p each
            z = (Xs - mu) / sd
            w = np.linalg.solve(self.chol_, z.T).T
            ll[:, k] = -0.5 * np.sum(w**2, axis=1) - np.sum(np.log(sd), axis=1)
        if prior == "empirical":
            ll += np.interp(np.stack([est - h, est, est + h], axis=1), self.grid_, self._log_prior(prior))
        curv = -(ll[:, 0] - 2.0 * ll[:, 1] + ll[:, 2]) / h**2
        with np.errstate(divide="ignore"):
            return np.where(curv > 0, 1.0 / np.sqrt(np.where(curv > 0, curv, 1.0)), np.inf)

    def fisher_information(self, t: np.ndarray) -> np.ndarray:
        """Expected information about age from the mean curves, dmu' Sigma^-1 dmu, at ages ``t``.

        Ignores the (small) contribution of the age dependence of the noise SD. 1/sqrt of this is the asymptotic SE
        of the estimate at that age; low values flag ages where the features carry little age information.
        """
        t = np.atleast_1d(np.asarray(t, dtype=float))
        g = self._dmu(t) / self._sd(t)  # derivative per unit noise, n x p
        w = np.linalg.solve(self.chol_, g.T).T
        return np.sum(w**2, axis=1)
