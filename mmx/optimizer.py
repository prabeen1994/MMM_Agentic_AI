"""
Deterministic budget optimiser.

1. Response curves: for every brand x media, simulate next-year incremental revenue from the fitted model
   at spend multipliers 0..3x (flighting pattern preserved, 13-week carry-over tail included), then fit a
   smooth Hill curve  R(x) = Rmax * (x/S0)^s / ((x/S0)^s + K^s). Smooth curves -> analytic gradients -> stable SLSQP.
2. Optimisation types:
     reallocate_within_brand   budget-neutral per brand (brand P&L owners keep their budget)
     reallocate_portfolio      budget-neutral for the company; brand budgets may flex +/- X%
     budget_change             new total budget (cuts or increases), maximise revenue or profit
     target_revenue            minimum spend that still delivers a revenue goal
     frontier                  efficient frontier: optimal revenue at each total budget level
   Objectives: incremental revenue or incremental gross profit (revenue x margin - spend).
   Business constraints: per-media min/max multipliers, brand flex, TV floor (brand building), etc.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize

from . import config as C

GRID = np.array([0, .1, .2, .35, .5, .65, .8, .9, 1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3])


def _hill(k, rmax, K, s):
    k = np.maximum(k, 1e-9)
    return rmax * k ** s / (k ** s + K ** s)


def build_curves(model):
    rows, curves = [], {}
    for b in C.BRANDS:
        for m in C.MEDIA:
            S0 = model.plan_spend(b, m)
            r = np.array([model.incremental_revenue(b, m, k) for k in GRID])
            try:
                p, _ = curve_fit(_hill, GRID, r, p0=[r[-1] * 1.5 + 1, 1.0, 1.2], bounds=([0, 0.05, 0.5], [np.inf, 20, 3]), maxfev=20000)
            except Exception:
                p = np.array([r[-1], 1.0, 1.0])
            fit_err = np.abs(_hill(GRID, *p) - r).max() / (np.abs(r).max() + 1)
            curves[(b, m)] = {"S0": S0, "p": p, "R0": _hill(1.0, *p), "fit_err": fit_err}
            for k, v in zip(GRID, r):
                rows.append((b, m, k, k * S0, v, _hill(k, *p)))
    return curves, pd.DataFrame(rows, columns=["brand", "media", "mult", "spend", "inc_rev_sim", "inc_rev_curve"])


class BudgetOptimizer:
    def __init__(self, curves, lo=0.5, hi=1.6, media_bounds=None):
        self.curves = curves
        self.keys = list(curves)
        self.S0 = np.array([curves[k]["S0"] for k in self.keys])
        self.lo, self.hi = lo, hi
        self.media_bounds = media_bounds or {}
        self.margin = np.array([C.BRANDS[b]["margin"] for b, _ in self.keys])

    def R(self, x):
        return np.array([_hill(xi / s0, *self.curves[k]["p"]) for xi, s0, k in zip(x, self.S0, self.keys)])

    def mroi(self, x, h=1e-4):
        return np.array([(_hill((xi * (1 + h)) / s0, *self.curves[k]["p"]) - _hill(xi / s0, *self.curves[k]["p"])) / (xi * h)
                         for xi, s0, k in zip(x, self.S0, self.keys)])

    def _bounds(self, lo=None, hi=None):
        out = []
        for (b, m), s0 in zip(self.keys, self.S0):
            l, h = self.media_bounds.get((b, m), self.media_bounds.get(m, (lo or self.lo, hi or self.hi)))
            out.append((l * s0, h * s0))
        return out

    def solve(self, mode="reallocate_portfolio", objective="revenue", budget_change_pct=0.0, brand_flex=0.25,
              brand=None, target=None, lo=None, hi=None):
        """Decision variables are spend MULTIPLIERS k (~1.0) -> well-scaled numerical gradients for SLSQP."""
        S0 = self.S0
        sc = S0 / 1e6                      # $M per unit multiplier
        total0 = S0.sum() / 1e6
        brands = np.array([b for b, _ in self.keys])
        bnds = [(l / s0, h / s0) for (l, h), s0 in zip(self._bounds(lo, hi), S0)]
        if brand:   # freeze all other brands
            bnds = [(1, 1) if b != brand else bd for b, bd in zip(brands, bnds)]
        R = lambda k: np.array([_hill(ki, *self.curves[key]["p"]) for ki, key in zip(k, self.keys)]) / 1e6

        def obj(k):
            r = R(k)
            return -(r.sum() if objective == "revenue" else (r * self.margin).sum() - (k * sc).sum())

        cons = []
        if mode == "reallocate_within_brand":
            for b in C.BRANDS:
                mk = brands == b
                cons.append({"type": "eq", "fun": lambda k, mk=mk: (k[mk] * sc[mk]).sum() - sc[mk].sum()})
        elif mode in ("reallocate_portfolio", "budget_change"):
            tot = total0 * (1 + budget_change_pct / 100)
            if brand:
                tot = total0 + sc[brands == brand].sum() * budget_change_pct / 100
            cons.append({"type": "eq", "fun": lambda k, T=tot: (k * sc).sum() - T})
            for b in C.BRANDS:
                mk = brands == b
                sb = sc[mk].sum()
                lo_b = sb * (1 - brand_flex + min(0, budget_change_pct) / 100)
                hi_b = sb * (1 + brand_flex + max(0, budget_change_pct) / 100)
                cons.append({"type": "ineq", "fun": lambda k, mk=mk, v=lo_b: (k[mk] * sc[mk]).sum() - v})
                cons.append({"type": "ineq", "fun": lambda k, mk=mk, v=hi_b: v - (k[mk] * sc[mk]).sum()})
        elif mode == "target_revenue":
            tgt = (target if target is not None else self.R(S0).sum()) / 1e6
            cons.append({"type": "ineq", "fun": lambda k: R(k).sum() - tgt})
            obj = lambda k: (k * sc).sum()
        k0 = np.clip(np.ones(len(S0)), [b[0] for b in bnds], [b[1] for b in bnds])
        res = minimize(obj, k0, method="SLSQP", bounds=bnds, constraints=cons,
                       options={"maxiter": 1000, "ftol": 1e-12, "eps": 1e-6})
        return self._summary(res.x * S0, mode, objective, res.success)

    def _summary(self, x, mode, objective, ok):
        r0, r1 = self.R(self.S0), self.R(x)
        df = pd.DataFrame({"brand": [k[0] for k in self.keys], "media": [k[1] for k in self.keys],
                           "spend_current": self.S0, "spend_optimal": x, "change_pct": x / self.S0 - 1,
                           "rev_current": r0, "rev_optimal": r1,
                           "mroi_current": self.mroi(self.S0), "mroi_optimal": self.mroi(x)})
        prof0 = (r0 * self.margin).sum() - self.S0.sum()
        prof1 = (r1 * self.margin).sum() - x.sum()
        summ = {"mode": mode, "objective": objective, "converged": bool(ok),
                "spend_current": self.S0.sum(), "spend_optimal": x.sum(),
                "inc_rev_current": r0.sum(), "inc_rev_optimal": r1.sum(), "rev_uplift_pct": r1.sum() / r0.sum() - 1,
                "roi_current": r0.sum() / self.S0.sum(), "roi_optimal": r1.sum() / x.sum(),
                "profit_current": prof0, "profit_optimal": prof1}
        return summ, df

    def frontier(self, levels=(-30, -20, -10, 0, 10, 20, 30, 40, 50), objective="revenue"):
        out = []
        for lv in levels:
            s, _ = self.solve("budget_change", objective, budget_change_pct=lv, brand_flex=0.6, lo=0.2, hi=2.5)
            out.append({"budget_change_pct": lv, "spend": s["spend_optimal"], "inc_rev": s["inc_rev_optimal"],
                        "roi": s["roi_optimal"], "profit": s["profit_optimal"]})
        return pd.DataFrame(out)

    def what_if(self, brand, changes: dict):
        """changes: {media: pct}; optional '__reallocate_to__': media receiving the freed money."""
        x = self.S0.copy()
        to = changes.get("__reallocate_to__")
        freed = 0.0
        for i, (b, m) in enumerate(self.keys):
            if b == brand and m in changes:
                new = x[i] * (1 + changes[m] / 100)
                freed += x[i] - new
                x[i] = new
        if to:
            j = self.keys.index((brand, to))
            x[j] += freed
        return self._summary(x, "what_if", "revenue", True)
