"""
Hierarchical Bayesian-style MMM (deterministic engine; agents configure it, never compute it).

Hierarchy:   Global media benchmark  ->  Category  ->  Brand  ->  Brand x Sales channel
  * Media response parameters (adstock decay, Hill half-saturation) are shared by all sales channels of a
    brand (same consumers see the same ad) and searched within benchmark ranges.
  * Media effects are estimated per brand x sales channel. Their priors are set in ROI space and
    partially pooled: brand ROI ~ N(category ROI, sd), category ROI ~ N(benchmark, sd).
  * Controls (price, promo, distribution, seasonality, events) are channel-specific.

Estimation: MAP of a linear-Gaussian model with Gaussian priors and sign constraints
(= ridge-to-prior with bounds), solved per brand x channel with scipy lsq_linear; hyper-parameters by
coordinate search; pooling by iterated empirical Bayes; uncertainty by residual block bootstrap.
Production upgrade path: identical structure in PyMC-Marketing / NumPyro with full NUTS posterior.
"""
from __future__ import annotations
import copy
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from . import config as C
from .transforms import geometric_adstock, hill

BASE_CONTROLS = ["trend", "sin1", "cos1", "sin2", "cos2", "festive", "price", "promo", "distribution"]
CTRL_BOUNDS = {"price": (-np.inf, 0), "promo": (0, np.inf), "distribution": (0, np.inf)}


@dataclass
class ModelConfig:
    version: str = "v1"
    extra_controls: list = field(default_factory=list)
    media_channel_restrict: dict = field(default_factory=lambda: {"Retail Media": ["E-Commerce"]})
    roi_prior_overrides: dict = field(default_factory=dict)   # (brand, media) -> dict(mean, sd, source)
    decay_overrides: dict = field(default_factory=dict)       # (brand, media) -> (low, high)
    events: list = field(default_factory=list)                 # dict(brand, channel, start, end, label)
    pooling: bool = True
    changelog: list = field(default_factory=list)

    def clone(self, version):
        c = copy.deepcopy(self)
        c.version = version
        return c


class HierarchicalMMM:
    def __init__(self, ads: pd.DataFrame, media: pd.DataFrame, cfg: ModelConfig):
        self.ads, self.media_df, self.cfg = ads.copy(), media.copy(), cfg
        self.weeks = np.sort(ads.week.unique())
        self.n = len(self.weeks)
        self.spend = {(b, m): self.media_df[self.media_df.brand == b].set_index("week")[m].reindex(self.weeks).fillna(0).values
                      for b in C.BRANDS for m in C.MEDIA}
        self.hyper, self.ref, self.fits = {}, {}, {}
        self.brand_roi_prior = {(b, m): (C.BENCHMARKS[m]["roi_mean"], C.BENCHMARKS[m]["roi_sd"], "benchmark")
                                for b in C.BRANDS for m in C.MEDIA}
        for (b, m), v in cfg.roi_prior_overrides.items():
            self.brand_roi_prior[(b, m)] = (v["mean"], v["sd"], v.get("source", "override"))

    # ---------------------------------------------------------------- design matrices
    def _controls(self, b, ch):
        d = self.ads[(self.ads.brand == b) & (self.ads.channel == ch)].set_index("week").reindex(self.weeks)
        woy = pd.DatetimeIndex(self.weeks).isocalendar().week.values.astype(float)
        t = np.arange(self.n) / 52
        X = {"const": np.ones(self.n), "trend": t,
             "sin1": np.sin(2 * np.pi * woy / 52), "cos1": np.cos(2 * np.pi * woy / 52),
             "sin2": np.sin(4 * np.pi * woy / 52), "cos2": np.cos(4 * np.pi * woy / 52),
             "festive": d.festive.values.astype(float), "price": d.price_index.values - 1,
             "promo": d.promo_depth.values, "distribution": (d.distribution.values - d.distribution.mean()) / 10}
        for c in self.cfg.extra_controls:
            v = d[c].values
            X[c] = (v - v.mean()) / v.std()
        for e in self.cfg.events:
            if e["brand"] == b and e["channel"] == ch:
                X["event:" + e["label"]] = ((self.weeks >= np.datetime64(e["start"])) &
                                            (self.weeks <= np.datetime64(e["end"]))).astype(float)
        return X, d

    def media_feature(self, b, m, spend=None, decay=None, hs=None):
        decay = self.hyper[(b, m)][0] if decay is None else decay
        hs = self.hyper[(b, m)][1] if hs is None else hs
        x = self.spend[(b, m)] if spend is None else spend
        a = geometric_adstock(x, decay)
        ref = self.ref.get((b, m, round(decay, 4)))
        if ref is None:
            a0 = geometric_adstock(self.spend[(b, m)], decay)
            ref = a0[a0 > 0].mean() if (a0 > 0).any() else 1.0
            self.ref[(b, m, round(decay, 4))] = ref
        return hill(a, hs * ref)

    def _allowed(self, m, ch):
        r = self.cfg.media_channel_restrict.get(m)
        return r is None or ch in r

    # ---------------------------------------------------------------- one brand x channel MAP fit
    def _fit_bc(self, b, ch, feats, sigma, y_override=None, rows=None):
        Xc, d = self._controls(b, ch)
        y = d.units.values if y_override is None else y_override
        ymean = d.units.values.mean()
        ys = y / ymean
        price = d.net_price.values
        names = list(Xc) + [m for m in C.MEDIA if self._allowed(m, ch)]
        X = np.column_stack([Xc[k] for k in Xc] + [feats[m] for m in names[len(Xc):]])
        rev_share = self._rev_share(b, ch)
        lo, hi = np.full(len(names), -np.inf), np.full(len(names), np.inf)
        mu, prec = np.zeros(len(names)), np.zeros(len(names))
        for j, nm in enumerate(names):
            if nm in CTRL_BOUNDS:
                lo[j], hi[j] = CTRL_BOUNDS[nm]
            if nm in C.MEDIA:
                lo[j] = 0
                share = 1.0 if self.cfg.media_channel_restrict.get(nm) else rev_share
                denom = ymean * (feats[nm] * price).sum() / self.spend[(b, nm)].sum()
                rm, rsd, _ = self.brand_roi_prior[(b, nm)]
                mu[j] = rm * share / denom
                prec[j] = 1 / (rsd * np.sqrt(share) / denom) ** 2
        idx = np.arange(self.n) if rows is None else rows
        w = np.sqrt(prec) * sigma
        A = np.vstack([X[idx], np.diag(w)[prec > 0]])
        rhs = np.concatenate([ys[idx], (w * mu)[prec > 0]])
        sol = lsq_linear(A, rhs, bounds=(lo, hi), method="bvls" if len(names) < 30 else "trf")
        beta = sol.x
        yhat = X @ beta
        resid = ys[idx] - yhat[idx]
        nlp = (resid ** 2).sum() / sigma ** 2 + ((beta - mu) ** 2 * prec).sum()
        return {"names": names, "beta": beta, "X": X, "ymean": ymean, "y": y, "yhat": yhat * ymean,
                "price": price, "mu": mu, "prec": prec, "nlp": nlp, "sigma": np.std(resid)}

    def _rev_share(self, b, ch):
        a = self.ads[self.ads.brand == b]
        return a[a.channel == ch].revenue.sum() / a.revenue.sum()

    def _fit_brand(self, b, sigma=None, rows=None):
        feats = {m: self.media_feature(b, m) for m in C.MEDIA}
        sig = sigma or {ch: 0.05 for ch in C.SALES_CHANNELS}
        return {ch: self._fit_bc(b, ch, feats, sig[ch], rows=rows) for ch in C.SALES_CHANNELS}

    # ---------------------------------------------------------------- hyper-parameter search
    def _search_hyper(self, b, passes=2):
        for m in C.MEDIA:
            lo, hi = self.cfg.decay_overrides.get((b, m), C.BENCHMARKS[m]["decay"])
            self.hyper[(b, m)] = ((lo + hi) / 2, np.mean(C.BENCHMARKS[m]["halfsat"]))
        sigma = {ch: 0.05 for ch in C.SALES_CHANNELS}
        for _ in range(passes):
            for m in C.MEDIA:
                lo, hi = self.cfg.decay_overrides.get((b, m), C.BENCHMARKS[m]["decay"])
                best = (np.inf, None)
                for dcy in np.linspace(lo, hi, 7):
                    for hs in np.linspace(*C.BENCHMARKS[m]["halfsat"], 6):
                        self.hyper[(b, m)] = (dcy, hs)
                        nlp = sum(f["nlp"] for f in self._fit_brand(b, sigma).values())
                        if nlp < best[0]:
                            best = (nlp, (dcy, hs))
                self.hyper[(b, m)] = best[1]
            fits = self._fit_brand(b, sigma)
            sigma = {ch: max(fits[ch]["sigma"], 0.01) for ch in C.SALES_CHANNELS}
        return sigma

    # ---------------------------------------------------------------- full fit with pooling
    def fit(self, pool_iters=3, bootstrap=40, log=None):
        self.sigma = {}
        for b in C.BRANDS:
            self.sigma[b] = self._search_hyper(b)
            if log:
                log(f"{b}: hyper-parameters searched ({len(C.MEDIA)} media x 42 grid x 2 passes)")
        for it in range(pool_iters if self.cfg.pooling else 1):
            self.fits = {b: self._fit_brand(b, self.sigma[b]) for b in C.BRANDS}
            roi = self.roi_table()
            if not self.cfg.pooling:
                break
            for m in C.MEDIA:
                bm, bsd = C.BENCHMARKS[m]["roi_mean"], C.BENCHMARKS[m]["roi_sd"]
                for cat in {v["category"] for v in C.BRANDS.values()}:
                    members = [b for b, v in C.BRANDS.items() if v["category"] == cat]
                    est = roi[(roi.media == m) & roi.brand.isin(members)].roi.values
                    tau = 0.35 * bm
                    cat_mean = (bm / bsd ** 2 + est.sum() / tau ** 2) / (1 / bsd ** 2 + len(est) / tau ** 2)
                    for b in members:
                        if self.brand_roi_prior[(b, m)][2] in ("benchmark", "pooled"):
                            self.brand_roi_prior[(b, m)] = (cat_mean, bsd, "pooled")
        self.fits = {b: self._fit_brand(b, self.sigma[b]) for b in C.BRANDS}
        self.boot = self._bootstrap(bootstrap) if bootstrap else None
        if log:
            log(f"Pooled fit complete ({pool_iters} empirical-Bayes iterations, {bootstrap} bootstrap draws)")
        return self

    def _bootstrap(self, R, block=8, seed=0):
        rng = np.random.default_rng(seed)
        draws = []
        for r in range(R):
            rows = []
            for b in C.BRANDS:
                feats = {m: self.media_feature(b, m) for m in C.MEDIA}
                for ch in C.SALES_CHANNELS:
                    f = self.fits[b][ch]
                    res = f["y"] - f["yhat"]
                    starts = rng.integers(0, self.n - block, self.n // block + 1)
                    e = np.concatenate([res[s:s + block] for s in starts])[:self.n]
                    fb = self._fit_bc(b, ch, feats, self.sigma[b][ch], y_override=f["yhat"] + e)
                    for j, nm in enumerate(fb["names"]):
                        if nm in C.MEDIA:
                            rows.append((r, b, nm, fb["beta"][j] * fb["ymean"] * (feats[nm] * fb["price"]).sum()))
            dfb = pd.DataFrame(rows, columns=["draw", "brand", "media", "rev"]).groupby(["draw", "brand", "media"]).rev.sum().reset_index()
            draws.append(dfb)
        d = pd.concat(draws)
        d["roi"] = d.rev / d.apply(lambda r: self.spend[(r.brand, r.media)].sum(), axis=1)
        # SD-based interval: percentile intervals of a penalised, bounded estimator can exclude the point estimate
        return d.groupby(["brand", "media"]).roi.std().rename("roi_sd").reset_index()

    # ---------------------------------------------------------------- outputs
    def contributions(self):
        rows = []
        for b in C.BRANDS:
            for ch in C.SALES_CHANNELS:
                f = self.fits[b][ch]
                comp = {}
                for j, nm in enumerate(f["names"]):
                    comp[nm] = f["X"][:, j] * f["beta"][j] * f["ymean"]
                base = sum(comp.pop(k) for k in ["const", "trend", "sin1", "cos1", "sin2", "cos2", "festive"])
                df = pd.DataFrame({"week": self.weeks, "brand": b, "channel": ch, "actual": f["y"],
                                   "fitted": f["yhat"], "net_price": f["price"], "base": base})
                for k, v in comp.items():
                    df[k] = v
                rows.append(df)
        return pd.concat(rows).fillna(0)

    def roi_table(self):
        rows = []
        for b in C.BRANDS:
            for m in C.MEDIA:
                rev, units = 0.0, 0.0
                feat = self.media_feature(b, m)
                for ch in C.SALES_CHANNELS:
                    f = self.fits[b][ch]
                    if m in f["names"]:
                        j = f["names"].index(m)
                        u = f["beta"][j] * f["ymean"] * feat
                        units += u.sum()
                        rev += (u * f["price"]).sum()
                sp = self.spend[(b, m)].sum()
                rows.append({"brand": b, "media": m, "spend": sp, "inc_units": units, "inc_revenue": rev,
                             "roi": rev / sp, "profit_roi": (rev * C.BRANDS[b]["margin"] - sp) / sp,
                             "decay": self.hyper[(b, m)][0], "halfsat": self.hyper[(b, m)][1],
                             "prior_roi": self.brand_roi_prior[(b, m)][0], "prior_source": self.brand_roi_prior[(b, m)][2]})
        df = pd.DataFrame(rows)
        if getattr(self, "boot", None) is not None:
            df = df.merge(self.boot, on=["brand", "media"], how="left")
            df["p10"] = (df.roi - 1.2816 * df.roi_sd).clip(lower=0)
            df["p90"] = df.roi + 1.2816 * df.roi_sd
        return df

    def diagnostics(self, holdout=13):
        rows = []
        for b in C.BRANDS:
            feats = {m: self.media_feature(b, m) for m in C.MEDIA}
            for ch in C.SALES_CHANNELS:
                f = self.fits[b][ch]
                y, yh = f["y"], f["yhat"]
                r = y - yh
                tr = np.arange(self.n - holdout)
                fo = self._fit_bc(b, ch, feats, self.sigma[b][ch], rows=tr)
                yo = fo["yhat"][-holdout:]
                rows.append({"brand": b, "channel": ch, "r2": 1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                             "mape": np.mean(np.abs(r / y)), "oos_mape": np.mean(np.abs((y[-holdout:] - yo) / y[-holdout:])),
                             "dw": (np.diff(r) ** 2).sum() / (r ** 2).sum(),
                             "max_abs_std_resid": np.max(np.abs(r / r.std()))})
        return pd.DataFrame(rows)

    def feature_correlation(self, b):
        F = pd.DataFrame({m: self.media_feature(b, m) for m in C.MEDIA})
        return F.corr()

    # ---------------------------------------------------------------- response for optimiser / what-if
    def incremental_revenue(self, b, m, mult, horizon=52, tail=13):
        """Incremental revenue of the planning year (last `horizon` weeks) when that year's spend for
        (b, m) is scaled by `mult`, including a `tail`-week carry-over after the year ends."""
        base = self.spend[(b, m)]
        def feat(k):
            s = np.concatenate([base[:-horizon], base[-horizon:] * k, np.zeros(tail)])
            return self.media_feature(b, m, spend=s)[-(horizon + tail):]
        f1, f0 = feat(mult), feat(0.0)
        rev = 0.0
        for ch in C.SALES_CHANNELS:
            f = self.fits[b][ch]
            if m in f["names"]:
                j = f["names"].index(m)
                p = np.concatenate([f["price"][-horizon:], np.full(tail, f["price"][-13:].mean())])
                rev += (f["beta"][j] * f["ymean"] * (f1 - f0) * p).sum()
        return rev

    def plan_spend(self, b, m, horizon=52):
        return self.spend[(b, m)][-horizon:].sum()
