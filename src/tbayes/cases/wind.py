"""Case 6: tomorrow's ERCOT wind energy, and how much of it to count on.

Real-world question: "A grid operator (or a gas plant's trader) must decide today how much of
tomorrow's wind to schedule. Under-delivery is bought back at scarcity prices; over-delivery is
curtailed or sold cheap. How much wind should be scheduled?"

Data: EIA-930 hourly balancing-authority data (public, no API key), ERCOT (`ERCO`), wind net
generation summed to daily GWh.

Model (log daily energy, robust AR(1) around a partially pooled month level):
    m_k     = mu + tau * z_k                      month levels, shrunk toward the annual mean
    level_d = m[month_d] + delta * years_d        delta: capacity growth per year (log scale)
    y_d     = level_d + phi * (y_{d-1} - level_{d-1}) + e_d,   e_d ~ StudentT(nu, 0, sigma)

Decision: with shortfall cost c_short and surplus cost c_over per GWh, the expected-cost-minimising
schedule is the c_over / (c_short + c_over) quantile of the predictive distribution (newsvendor).
A point forecast always schedules the median, so it is wrong exactly when the costs are uneven.
Baselines: persistence (tomorrow = today) and climatology (this month's history), each with
empirical residual quantiles from the training period.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import numpyro
import numpyro.distributions as dist

from .. import config, core

EIA_URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/{}.csv"
EIA_FILES = ["EIA930_BALANCE_2024_Jan_Jun", "EIA930_BALANCE_2024_Jul_Dec",
             "EIA930_BALANCE_2025_Jan_Jun", "EIA930_BALANCE_2025_Jul_Dec",
             "EIA930_BALANCE_2026_Jan_Jun", "EIA930_BALANCE_2026_Jul_Dec"]   # the current half grows daily
EIA_DIR = config.DATA / "raw" / "eia930"
FUEL = "Wind"                    # EIA renamed the column mid-2024 ("Wind" -> "Wind without/with
                                 # Integrated Battery Storage"), so columns are matched, not named.
TEST_DAYS = 120
C_SHORT, C_OVER = 4.0, 1.0       # shortfall is 4x as costly as surplus (scarcity pricing)


def fetch(refresh_latest=True):
    """Download the six-month files. The newest one is re-downloaded so the test window is current."""
    import urllib.request
    EIA_DIR.mkdir(parents=True, exist_ok=True)
    for name in EIA_FILES:
        path = EIA_DIR / f"{name}.csv"
        if path.exists() and not (refresh_latest and name == EIA_FILES[-1]):
            continue
        req = urllib.request.Request(EIA_URL.format(name), headers={"User-Agent": "thinking-bayesian/0.1"})
        with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as f:
            f.write(r.read())
        print(f"fetched {name} ({path.stat().st_size / 1e6:.0f} MB)")


def _fuel_cols(path, fuel):
    header = pd.read_csv(path, nrows=0).columns
    return [c for c in header if f"from {fuel}" in c and c.endswith("(Adjusted)")]


def load_daily(ba="ERCO", fuel=FUEL):
    """Daily GWh for one balancing authority and fuel. Days with any missing hour are dropped."""
    frames = []
    for name in EIA_FILES:
        path = EIA_DIR / f"{name}.csv"
        if not path.exists():
            raise SystemExit(f"{path} missing: run `python -m tbayes wind --real --fetch` first")
        cols = _fuel_cols(path, fuel)
        d = pd.read_csv(path, usecols=["Balancing Authority", "Data Date", "Hour Number", *cols],
                        thousands=",", low_memory=False)
        d = d[d["Balancing Authority"] == ba]
        mw = d[cols].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
        frames.append(pd.DataFrame({"date": d["Data Date"], "mw": mw}))
    h = pd.concat(frames).drop_duplicates()
    g = h.groupby("date")["mw"].agg(["sum", "size", lambda s: s.isna().sum()])
    g.columns = ["mwh", "hours", "missing"]
    g = g[(g["hours"] >= 23) & (g["missing"] == 0)]               # 23/25 on DST days
    dates = [datetime.strptime(s, "%m/%d/%Y").date() for s in g.index]
    out = pd.DataFrame({"date": dates, "gwh": g["mwh"].to_numpy() / 1e3}).sort_values("date")
    out = out[out["gwh"] > 0].reset_index(drop=True)
    out["month"] = [d.month - 1 for d in out["date"]]
    out["day"] = [(d - out["date"].iloc[0]).days for d in out["date"]]
    return out


def simulate(n_days=1000, mu=5.7, tau=0.15, delta=0.08, phi=0.6, sigma=0.3, nu=5.0, seed=config.SEED):
    """Daily series with the same structure as the model and ERCOT-like scale (~300 GWh/day)."""
    rng = np.random.default_rng(seed)
    m = mu + tau * rng.standard_normal(12)
    day = np.arange(n_days)
    month = (day // 30.44 % 12).astype(int)
    level = m[month] + delta * day / 365.25
    y = np.empty(n_days)
    y[0] = level[0]
    for d in range(1, n_days):
        y[d] = level[d] + phi * (y[d - 1] - level[d - 1]) + sigma * rng.standard_t(nu)
    df = pd.DataFrame({"day": day, "month": month, "gwh": np.exp(y)})
    return df, {"mu": mu, "delta": delta, "phi": phi, "sigma": sigma, "nu": nu, "m": m}


def consecutive_pairs(df):
    """Index of rows whose previous row is exactly the previous day (gaps break the AR link)."""
    return np.where(np.diff(df["day"].to_numpy()) == 1)[0] + 1


def model(y_prev, month_prev, month, yr_prev, yr, y=None):
    mu = numpyro.sample("mu", dist.Normal(5.0, 3.0))
    tau = numpyro.sample("tau", dist.HalfNormal(0.5))
    with numpyro.plate("months", 12):
        z = numpyro.sample("z", dist.Normal(0.0, 1.0))
    m = numpyro.deterministic("m", mu + tau * z)
    phi = numpyro.sample("phi", dist.Uniform(-1.0, 1.0))
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.5))
    nu = numpyro.sample("nu", dist.Gamma(2.0, 0.1))
    delta = numpyro.sample("delta", dist.Normal(0.0, 0.2))      # +-20%/yr is generous
    loc = m[month] + delta * yr + phi * (y_prev - m[month_prev] - delta * yr_prev)
    with numpyro.plate("days", len(month)):
        numpyro.sample("y", dist.StudentT(nu, loc, sigma), obs=y)


def split(df, test_days=TEST_DAYS):
    """Temporal split: the last `test_days` rows are never seen in fitting. `day` keeps counting
    from the start of the series in both halves so the trend term lines up."""
    return df.iloc[:-test_days].reset_index(drop=True), df.iloc[-test_days - 1:].reset_index(drop=True)


def _pairs(df):
    idx = consecutive_pairs(df)
    y = np.log(df["gwh"].to_numpy())
    mo = df["month"].to_numpy()
    yr = df["day"].to_numpy() / 365.25
    return dict(y_prev=y[idx - 1], month_prev=mo[idx - 1], month=mo[idx],
                yr_prev=yr[idx - 1], yr=yr[idx]), y[idx]


def fit(train, **mcmc_kw):
    data, y = _pairs(train)
    return core.fit(model, **data, y=y, **mcmc_kw)


def predictive(mcmc, test, n_draws=2000, seed=config.SEED):
    """One-step-ahead predictive draws (GWh) for each test day, given the actual previous day.
    Parameters are fit once on the training period, not refit as the test window rolls."""
    s = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    rng = np.random.default_rng(seed)
    pick = rng.integers(len(s["phi"]), size=n_draws)
    data, y = _pairs(test)
    m, delta = s["m"][pick], s["delta"][pick, None]
    loc = (m[:, data["month"]] + delta * data["yr"][None]
           + s["phi"][pick, None] * (data["y_prev"][None] - m[:, data["month_prev"]] - delta * data["yr_prev"][None]))
    eps = s["sigma"][pick, None] * rng.standard_t(s["nu"][pick, None], size=loc.shape)
    return np.exp(loc + eps), np.exp(y)


def baselines(train, test, n_draws=2000, seed=config.SEED):
    """Persistence and climatology predictive samples, both built from training data only."""
    rng = np.random.default_rng(seed)
    tr, y_tr = _pairs(train)
    resid = rng.choice(y_tr - tr["y_prev"], n_draws)              # persistence errors, log scale
    data, _ = _pairs(test)
    persist = np.exp(data["y_prev"][None] + resid[:, None])
    gwh, months = train["gwh"].to_numpy(), train["month"].to_numpy()
    clim = np.stack([rng.choice(gwh[months == k] if np.any(months == k) else gwh, n_draws)
                     for k in data["month"]], axis=1)
    return {"persistence": persist, "climatology": clim}


def crps(draws, obs):
    """Sample CRPS per day: E|X - y| - 0.5 E|X - X'| (lower is better, same units as y)."""
    draws = np.sort(draws, axis=0)
    n = draws.shape[0]
    term1 = np.mean(np.abs(draws - obs[None]), axis=0)
    i = np.arange(1, n + 1)[:, None]
    term2 = np.sum((2 * i - n - 1) * draws, axis=0) / (n * n)   # = 0.5 E|X - X'|
    return term1 - term2


def schedule_cost(q, actual, c_short=C_SHORT, c_over=C_OVER):
    return c_short * np.maximum(q - actual, 0) + c_over * np.maximum(actual - q, 0)


def evaluate(draws_by_method, actual, c_short=C_SHORT, c_over=C_OVER):
    """Accuracy, calibration and the cost of each scheduling rule on the held-out days."""
    q_star = c_over / (c_short + c_over)
    out = {}
    for name, d in draws_by_method.items():
        lo80, hi80 = np.quantile(d, [0.1, 0.9], axis=0)
        out[name] = {"crps_gwh": float(crps(d, actual).mean()),
                     "mae_median_gwh": float(np.mean(np.abs(np.median(d, 0) - actual))),
                     "coverage80": float(np.mean((actual >= lo80) & (actual <= hi80))),
                     "cost_schedule_median": float(schedule_cost(np.median(d, 0), actual, c_short, c_over).mean()),
                     f"cost_schedule_q{q_star:.2f}": float(schedule_cost(np.quantile(d, q_star, 0), actual,
                                                                          c_short, c_over).mean())}
    return out
