"""Fit the distribution of forecast errors and turn a forecast into a pmf.

Model
-----
For one lead time, with ``error = observed high - forecast high``::

    error = bias + c1 * x1 + ... + ck * xk + sigma(spread) * Z
    log sigma(spread) = g0 + g1 * (spread - SPREAD_REF)

The ``x`` are optional covariates that were known when the forecast was
issued, each scaled so that 0 means "no extra information":

* a second opinion: another model's forecast minus the primary forecast
  (GFS MOS, NAM MOS or LAMP minus NBM); ``c`` is how far to lean towards it;
* how the primary forecast moved since its previous run;
* how wrong recent forecasts were against the thermometer so far.

On the target day itself the high can no longer end below what has already
been measured; ``use_observed_floor`` cuts the distribution off there.

The basic GFS coefficient is estimated jointly with bias and spread.
In the expanded model the ``c`` are estimated by ridge regression (weighted least squares with a
small penalty, so that correlated covariates share the weight instead of
fighting over it); bias, scale and tail shape then come from maximum
likelihood on what is left.

``spread`` is the ensemble standard deviation that the National Blend of
Models publishes with each forecast; ``g1 > 0`` means "trust the forecast less
on days the models disagree". ``Z`` is the standardised error and comes from
one of three families:

``normal``     Z ~ N(0, 1)
``student_t``  Z ~ Student-t with fitted degrees of freedom (fat tails)
``empirical``  Z resampled from the training residuals (kernel-smoothed), so
               skew and fat tails are taken from the data

Observed highs are integers, so the likelihood is interval-censored: the
probability of observing ``y`` is the mass the model puts on
``[y - 0.5, y + 0.5)``.

Nothing here knows about dates. Choosing which past forecast/observation
pairs are legal training data (no look-ahead) is ``select_training``'s job.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

from src.config import STANDARD_UTC_OFFSET_HOURS

from src.probability_model import HighDistribution

FAMILIES = ("normal", "student_t", "empirical")
SPREAD_REF = 2.0  # typical NBM spread (deg F); centres the spread term
SECOND_OPINION = "second_opinion_f"  # the covariate behind ``use_second_opinion``
OBSERVED_FLOOR = "obs_max_so_far_f"  # highest reading on the target day when the run became usable
_MIN_PROB = 1e-9
_TAIL = 30  # the pmf covers forecast + bias +/- _TAIL degrees


def _interval_prob(cdf, y, mu, sigma):
    upper = cdf((y + 0.5 - mu) / sigma)
    lower = cdf((y - 0.5 - mu) / sigma)
    return np.clip(upper - lower, _MIN_PROB, 1.0)


@dataclass
class ForecastErrorModel:
    """Bias + (optionally spread-dependent) scale + residual family."""

    family: str = "empirical"
    use_spread: bool = True
    use_second_opinion: bool = False
    covariates: tuple = ()  # names of further mean covariates (table columns)
    ridge: float = 0.02  # penalty on standardised coefficients; 0 = least squares
    use_observed_floor: bool = False  # ``predict_row`` cuts the pmf below the high already measured
    # fitted state ----------------------------------------------------------
    bias: float = np.nan
    log_sigma0: float = np.nan
    spread_coef: float = 0.0
    coefs: dict = field(default_factory=dict)
    df: float = np.inf
    default_spread: float = SPREAD_REF
    residuals_z: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    residual_weights: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    bandwidth: float = 0.0
    n_train: int = 0

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        self.covariates = tuple(self.covariates)

    @property
    def covariate_names(self) -> tuple:
        """Every mean covariate, the second opinion first."""
        first = (SECOND_OPINION,) if self.use_second_opinion else ()
        return first + tuple(name for name in self.covariates if name not in first)

    @property
    def second_opinion_coef(self) -> float:
        return float(self.coefs.get(SECOND_OPINION, 0.0))

    # ------------------------------------------------------------------ fit
    def fit(self, forecast_f, observed_f, spread_f=None, weights=None, second_opinion_f=None,
            covariates=None) -> "ForecastErrorModel":
        """``covariates`` is a table (or mapping of arrays) with a column per
        name in ``self.covariates``; missing values count as 0."""
        forecast = np.asarray(forecast_f, dtype=float)
        observed = np.asarray(observed_f, dtype=float)
        if forecast.shape != observed.shape or forecast.ndim != 1:
            raise ValueError("forecast_f and observed_f must be 1-D arrays of equal length")
        keep = np.isfinite(forecast) & np.isfinite(observed)
        w = np.ones(forecast.size) if weights is None else np.asarray(weights, dtype=float)
        spread = self._clean_spread(spread_f, forecast.size, fitting=True)
        design = self._design(second_opinion_f, covariates, forecast.size)
        forecast, observed, spread, w, design = forecast[keep], observed[keep], spread[keep], w[keep], design[keep]
        if forecast.size < 20:
            raise ValueError(f"Need at least 20 forecast/observation pairs, got {forecast.size}")
        w = w / w.sum()
        error = observed - forecast
        x = spread - SPREAD_REF
        fit_spread = self.use_spread and np.ptp(x) > 0
        fit_df = self.family == "student_t"

        # Preserve the original empirical_gfs fit: estimate the GFS weight
        # jointly with bias and spread. Ridge is for the expanded feature set.
        joint_gfs = self.use_second_opinion and not self.covariates and np.ptp(design[:, 0]) > 0
        coefs = np.zeros(1) if joint_gfs else self._ridge(design, error, w)
        self.coefs = dict(zip(self.covariate_names, coefs))
        shift = design @ coefs
        remaining = error - shift
        mean0 = float(np.dot(w, remaining))
        sd0 = float(np.sqrt(np.dot(w, (remaining - mean0) ** 2)))
        start = [mean0, np.log(max(sd0, 0.5))] + ([0.0] if fit_spread else []) + ([0.0] if joint_gfs else []) + ([np.log(8.0)] if fit_df else [])

        def unpack(theta):
            bias, g0 = theta[0], theta[1]
            g1 = theta[2] if fit_spread else 0.0
            df = 2.05 + np.exp(min(theta[-1], 6.0)) if fit_df else np.inf
            return bias, g0, g1, df

        def negative_log_likelihood(theta):
            bias, g0, g1, df = unpack(theta)
            sigma = np.exp(np.clip(g0 + g1 * x, -3, 4))
            cdf = stats.norm.cdf if not np.isfinite(df) else (lambda z: stats.t.cdf(z, df))
            location = bias + theta[2 + int(fit_spread)] * design[:, 0] if joint_gfs else bias
            return -float(np.dot(w, np.log(_interval_prob(cdf, remaining, location, sigma))))

        result = optimize.minimize(negative_log_likelihood, start, method="Nelder-Mead",
                                   options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 4000})
        if not result.success or not np.isfinite(result.fun):
            raise ValueError(f"Forecast fit failed: {result.message}")
        if joint_gfs:
            self.coefs[SECOND_OPINION] = float(result.x[2 + int(fit_spread)])
            remaining = error - self.coefs[SECOND_OPINION] * design[:, 0]
        self.bias, self.log_sigma0, self.spread_coef, self.df = unpack(result.x)
        self.n_train = int(forecast.size)

        sigma = self.sigma(spread)
        z = (remaining - self.bias) / sigma
        # Kernel bandwidth: Silverman's rule, floored so that integer-valued
        # errors do not produce a comb-shaped pmf. Smoothing adds h^2 to the
        # variance, so residuals and bandwidth are shrunk by a common factor
        # to keep the spread of the smoothed distribution equal to the data's.
        effective_n = 1.0 / np.sum(w**2)
        h = max(1.06 * effective_n ** (-0.2), 0.5 / float(np.median(sigma)))
        centre = float(np.dot(w, z))
        variance = float(np.dot(w, (z - centre) ** 2))
        shrink = np.sqrt(variance / (variance + h**2)) if variance > 0 else 1.0
        self.residuals_z = centre + (z - centre) * shrink
        self.bandwidth = h * shrink
        self.residual_weights = w
        return self

    def fit_frame(self, train: pd.DataFrame, weights=None) -> "ForecastErrorModel":
        """Fit from a pairs table (columns ``forecast_f``, ``observed_f``, ...)."""
        return self.fit(train["forecast_f"], train["observed_f"], train.get("spread_f"), weights,
                        train.get(SECOND_OPINION), covariates=train)

    def predict_row(self, row) -> HighDistribution:
        """Predict from one row of a pairs table (a Series or a mapping).

        With ``use_observed_floor`` the day's high cannot end below the
        highest reading the row reports for the target day so far.
        """
        dist = self.predict(row["forecast_f"], row.get("spread_f"), row.get(SECOND_OPINION), covariates=row)
        return dist.floored_at(row.get(OBSERVED_FLOOR)) if self.use_observed_floor else dist

    def _design(self, second_opinion_f, covariates, size) -> np.ndarray:
        """Covariate matrix, one column per name; missing -> 0 ("no information")."""
        columns = []
        for name in self.covariate_names:
            if name == SECOND_OPINION and second_opinion_f is not None:
                values = second_opinion_f
            elif covariates is not None and name in covariates:
                values = covariates[name]
            elif name == SECOND_OPINION:
                values = np.zeros(size)
            else:
                raise KeyError(f"covariate {name!r} was not supplied")
            column = np.atleast_1d(np.asarray(values, dtype=float)).copy()
            if column.size != size:
                raise ValueError(f"covariate {name!r} has {column.size} values, expected {size}")
            column[~np.isfinite(column)] = 0.0
            columns.append(column)
        return np.column_stack(columns) if columns else np.zeros((size, 0))

    def _ridge(self, design, error, w) -> np.ndarray:
        """Weighted ridge regression of the error on the covariates.

        Columns are centred and scaled to unit weighted variance, so ``ridge``
        means the same thing for every covariate; the intercept is free.
        """
        if design.shape[1] == 0:
            return np.zeros(0)
        centre = w @ design
        scale = np.sqrt(w @ (design - centre) ** 2)
        active = scale > 1e-9  # a constant column carries no information
        coefs = np.zeros(design.shape[1])
        if not active.any():
            return coefs
        z = (design[:, active] - centre[active]) / scale[active]
        target = error - float(w @ error)
        gram = z.T @ (z * w[:, None]) + self.ridge * np.eye(z.shape[1])
        coefs[active] = np.linalg.solve(gram, z.T @ (w * target)) / scale[active]
        return coefs

    def _clean_spread(self, spread_f, size, fitting=False):
        if spread_f is None or not self.use_spread:
            return np.full(size, SPREAD_REF)
        spread = np.asarray(spread_f, dtype=float).copy()
        if fitting:
            finite = spread[np.isfinite(spread)]
            self.default_spread = float(np.median(finite)) if finite.size else SPREAD_REF
        spread[~np.isfinite(spread)] = self.default_spread
        return spread

    def sigma(self, spread_f=None):
        """Scale of the error distribution for a given ensemble spread."""
        if spread_f is None:
            spread = np.asarray(self.default_spread, dtype=float)
        else:
            spread = np.asarray(spread_f, dtype=float)
            spread = np.where(np.isfinite(spread), spread, self.default_spread)
        if not self.use_spread:
            spread = np.full_like(spread, SPREAD_REF)
        return np.exp(np.clip(self.log_sigma0 + self.spread_coef * (spread - SPREAD_REF), -3, 4))

    # -------------------------------------------------------------- predict
    def predict(self, forecast_f: float, spread_f: float | None = None,
                second_opinion_f: float | None = None, covariates=None) -> HighDistribution:
        """Predictive pmf of the observed integer high given one forecast.

        A covariate that is missing (not passed, None or NaN) counts as 0.
        """
        if not np.isfinite(self.bias):
            raise RuntimeError("Model is not fitted")
        if not np.isfinite(forecast_f):
            raise ValueError("forecast_f must be finite")
        mu = float(forecast_f) + self.bias + self.mean_shift(second_opinion_f, covariates)
        sigma = float(self.sigma(spread_f))
        temps = np.arange(int(np.floor(mu)) - _TAIL, int(np.ceil(mu)) + _TAIL + 1)
        edges = np.append(temps - 0.5, temps[-1] + 0.5)
        z = (edges - mu) / sigma
        if self.family == "normal":
            cdf = stats.norm.cdf(z)
        elif self.family == "student_t":
            cdf = stats.t.cdf(z, self.df)
        else:  # Gaussian-kernel smoothed empirical cdf of standardised residuals
            cdf = stats.norm.cdf((z[:, None] - self.residuals_z[None, :]) / self.bandwidth) @ self.residual_weights
        return HighDistribution(temps, np.clip(np.diff(cdf), 0.0, None) + 1e-12)

    def mean_shift(self, second_opinion_f=None, covariates=None) -> float:
        """How far the covariates move the centre of the forecast (deg F)."""
        total = 0.0
        for name, coef in self.coefs.items():
            value = second_opinion_f if name == SECOND_OPINION and second_opinion_f is not None else None
            if value is None and covariates is not None:
                value = covariates.get(name)
            if value is not None and np.isfinite(float(value)):
                total += coef * float(value)
        return total

    def summary(self) -> dict:
        return {
            "family": self.family,
            "n_train": self.n_train,
            "bias_f": round(float(self.bias), 3),
            "sigma_at_typical_spread_f": round(float(self.sigma(SPREAD_REF)), 3),
            "sigma_multiplier_per_deg_spread": round(float(np.exp(self.spread_coef)), 3),
            "second_opinion_weight": round(float(self.second_opinion_coef), 3),
            "covariate_weights": {name: round(float(coef), 3) for name, coef in self.coefs.items()},
            "student_t_df": None if not np.isfinite(self.df) else round(float(self.df), 2),
        }


# --------------------------------------------------------------------------- #
# Training-set selection (the no-look-ahead rule lives here)
# --------------------------------------------------------------------------- #
def day_of_year_distance(dates: pd.Series, target: pd.Timestamp) -> np.ndarray:
    gap = (dates.dt.dayofyear - target.dayofyear).abs().to_numpy()
    return np.minimum(gap, 365 - gap)


def select_training(pairs: pd.DataFrame, as_of, target_date=None, lead_hours: int | None = None,
                    season_window_days: int = 45, lookback_years: float = 5.0,
                    lead_tolerance_hours: int = 1, *, known_at_utc=None) -> pd.DataFrame:
    """Rows of ``pairs`` that were knowable at ``as_of`` and resemble the target.

    * no look-ahead: only target dates strictly before the ``as_of`` date,
      i.e. days whose official high had already been published;
    * same lead time (errors grow with lead), within ``lead_tolerance_hours``
      because the NBM moved its run times by one hour in May 2026;
    * same season: day of year within ``season_window_days`` of the target
      (winter errors differ from summer errors);
    * at most ``lookback_years`` back, because the NBM itself is upgraded.
    """
    as_of = pd.Timestamp(as_of).normalize()
    target = pd.Timestamp(target_date).normalize() if target_date is not None else as_of
    mask = (pairs["target_date"] < as_of) & (pairs["target_date"] >= as_of - pd.Timedelta(days=round(365.25 * lookback_years)))
    if known_at_utc is not None:
        # Older caches lack product issue times. Allow a full climate day for publication.
        fallback = pairs["target_date"] + pd.Timedelta(days=2, hours=-STANDARD_UTC_OFFSET_HOURS)
        issued = pairs.get("verification_utc", fallback).fillna(fallback)
        mask &= issued <= pd.Timestamp(known_at_utc)
    if lead_hours is not None:
        mask &= (pairs["lead_hours"] - lead_hours).abs() <= lead_tolerance_hours
    mask &= day_of_year_distance(pairs["target_date"], target) <= season_window_days
    return pairs[mask & pairs["forecast_f"].notna() & pairs["observed_f"].notna()]


def fit_for_target(pairs: pd.DataFrame, as_of, target_date, lead_hours: int, family: str = "empirical",
                   use_spread: bool = True, use_second_opinion: bool = False, season_window_days: int = 45,
                   lookback_years: float = 5.0, recency_half_life_days: float | None = None,
                   covariates: tuple = (), **options) -> ForecastErrorModel:
    """Select legal training data for one target and fit a model on it."""
    train = select_training(pairs, as_of, target_date, lead_hours, season_window_days, lookback_years)
    weights = None
    if recency_half_life_days:
        age = (pd.Timestamp(as_of).normalize() - train["target_date"]).dt.days.to_numpy()
        weights = 0.5 ** (age / recency_half_life_days)
    model = ForecastErrorModel(family=family, use_spread=use_spread, use_second_opinion=use_second_opinion,
                               covariates=covariates, **options)
    return model.fit_frame(train, weights)
