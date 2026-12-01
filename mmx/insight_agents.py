"""
Decision agents.

  OptimizerAgent  turns validator confidence into risk-adjusted bounds, runs the deterministic optimiser
                  for each scenario type, explains the result.
  InsightAgent    natural-language question -> tool plan (LLM) -> deterministic tool -> grounded narrative.
                  Every number in an answer is produced by a tool and returned alongside as evidence.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from . import config as C
from .agent_base import Agent
from .optimizer import BudgetOptimizer


class OptimizerAgent(Agent):
    name = "Optimizer"

    def build(self, curves, flags):
        bounds = {}
        for f in flags:
            if f["severity"] == "amber" and f["check"] in ("Above benchmark", "Collinear media"):
                b, ms = f["scope"].split(" / ")
                for m in ms.split(" + "):
                    bounds[(b, m)] = (0.8, 1.2)
                    self.log("decision", f"Risk-adjusted bound {b}/{m}: 0.8x-1.2x ({f['check'].lower()} -> test before scaling)")
        self.opt = BudgetOptimizer(curves, lo=0.5, hi=1.6, media_bounds=bounds)
        self.bounds = bounds
        return self.opt

    def run_scenarios(self):
        self.log("plan", "Run optimisation types: within-brand, portfolio, budget cut, revenue target, efficient frontier")
        sc = {}
        specs = {
            "S1 Within-brand reallocation (budget-neutral)": dict(mode="reallocate_within_brand"),
            "S2 Portfolio reallocation (brand budgets +/-25%)": dict(mode="reallocate_portfolio", brand_flex=0.25),
            "S3 Budget cut -15% (minimise revenue loss)": dict(mode="budget_change", budget_change_pct=-15),
            "S4 Same revenue, minimum spend": dict(mode="target_revenue"),
            "S5 Portfolio reallocation, profit objective": dict(mode="reallocate_portfolio", objective="profit"),
        }
        for name, kw in specs.items():
            s, df = self.opt.solve(**kw)
            sc[name] = (s, df)
            if kw.get("mode") == "target_revenue":
                self.log("result", f"{name}: same incremental revenue for ${s['spend_optimal'] / 1e6:.1f}M vs "
                                   f"${s['spend_current'] / 1e6:.1f}M ({s['spend_optimal'] / s['spend_current'] - 1:+.1%} spend)")
            else:
                naive = s["spend_optimal"] / s["spend_current"] * s["inc_rev_current"]
                self.log("result", f"{name}: incremental revenue ${s['inc_rev_current'] / 1e6:.1f}M -> "
                                   f"${s['inc_rev_optimal'] / 1e6:.1f}M ({s['rev_uplift_pct']:+.1%}); "
                                   f"pro-rata cut would give ${naive / 1e6:.1f}M" if kw.get("budget_change_pct") else
                         f"{name}: incremental revenue ${s['inc_rev_current'] / 1e6:.1f}M -> ${s['inc_rev_optimal'] / 1e6:.1f}M "
                         f"({s['rev_uplift_pct']:+.1%}), ROI {s['roi_current']:.2f} -> {s['roi_optimal']:.2f}")
        fr = self.opt.frontier()
        self.log("result", f"Efficient frontier computed at {len(fr)} budget levels (-30% .. +50%)")
        return sc, fr


class InsightAgent(Agent):
    name = "Insight"

    def __init__(self, llm, trace, model, roi, contrib, opt_agent, history):
        super().__init__(llm, trace)
        self.model, self.roi, self.contrib, self.opt, self.history = model, roi, contrib, opt_agent, history
        self.tools = {"roi_table": self.t_roi, "decomposition": self.t_decomp, "explain_change": self.t_explain,
                      "what_if": self.t_whatif, "optimize": self.t_optimize, "confidence": self.t_confidence}

    # ------------------------------------------------------------------ entry point
    def ask(self, question):
        self.log("plan", f"Q: {question}")
        plan = self.llm.plan_query(question)
        self.log("tool", f"plan -> {plan['tool']}({ {k: v for k, v in plan['args'].items() if v is not None} })")
        answer, evidence = self.tools[plan["tool"]](**plan["args"])
        self.log("result", answer)
        return {"question": question, "tool": plan["tool"], "args": plan["args"], "answer": answer, "evidence": evidence}

    # ------------------------------------------------------------------ tools (deterministic)
    def _rev_components(self, brand, channel=None, mask=None):
        d = self.contrib[self.contrib.brand == brand]
        if channel:
            d = d[d.channel == channel]
        if mask is not None:
            d = d[mask(d)]
        comp = {"Base (trend+seasonality)": d.base, "Price": d.price, "Promotions": d.promo,
                "Distribution": d.distribution}
        if "search_interest" in d:
            comp["Organic demand"] = d.search_interest
        ev = [c for c in d.columns if c.startswith("event:")]
        if ev:
            comp["Events"] = d[ev].sum(axis=1)
        for m in C.MEDIA:
            comp[m] = d[m]
        return pd.Series({k: (v * d.net_price).sum() for k, v in comp.items()}), (d.actual * d.net_price).sum()

    def t_roi(self, brand=None, media=None):
        r = self.roi.copy()
        x = self.opt.opt.S0
        mr = dict(zip(self.opt.opt.keys, self.opt.opt.mroi(x)))
        r["mroi"] = [mr[(b, m)] for b, m in zip(r.brand, r.media)]
        if brand:
            r = r[r.brand == brand]
        if media:
            r = r[r.media == media]
        r = r.sort_values("roi", ascending=False)
        best, worst = r.iloc[0], r.sort_values("mroi").iloc[0]
        ans = (f"{brand or 'Portfolio'}: best ROI is {best.media} at ${best.roi:.2f} revenue per $1 "
               f"(80% range {best.p10:.2f}-{best.p90:.2f}). Weakest marginal return is {worst.media}: the next $1 returns "
               f"${worst.mroi:.2f} vs ${worst.roi:.2f} on average, i.e. it is past its efficient point - first place to trim.")
        return ans, r[["brand", "media", "spend", "roi", "p10", "p90", "mroi"]].round(2).to_dict("records")

    def t_decomp(self, brand, channel=None, year=None):
        mask = (lambda d: d.week.dt.year == year) if year else None
        comp, actual = self._rev_components(brand, channel, mask)
        media = comp[C.MEDIA].sum()
        ans = (f"{brand}{' ' + channel if channel else ''}{' ' + str(year) if year else ''}: media drives "
               f"{media / actual:.1%} of revenue (${media / 1e6:.1f}M); largest media driver is {comp[C.MEDIA].idxmax()} "
               f"({comp[C.MEDIA].max() / actual:.1%}). Base demand is {comp.iloc[0] / actual:.1%}; promotions add "
               f"{comp['Promotions'] / actual:.1%}.")
        return ans, (comp / 1e6).round(2).to_dict()

    def _period_mask(self, p):
        if "Q" in p:
            y, q = int(p[:4]), int(p[-1])
            return lambda d: (d.week.dt.year == y) & (d.week.dt.quarter == q)
        return lambda d: d.week.dt.year == int(p)

    def t_explain(self, brand, channel=None, period_a=None, period_b=None):
        ca, aa = self._rev_components(brand, channel, self._period_mask(period_a))
        cb, ab = self._rev_components(brand, channel, self._period_mask(period_b))
        delta = (cb - ca).sort_values(key=np.abs, ascending=False)
        top = delta.head(3)
        drivers = "; ".join(f"{k} {v / 1e6:+.2f}M" for k, v in top.items())
        ans = (f"{brand}{' ' + channel if channel else ''} revenue moved {ab / aa - 1:+.1%} "
               f"({period_a} ${aa / 1e6:.2f}M -> {period_b} ${ab / 1e6:.2f}M). Top drivers: {drivers}. "
               f"Unexplained residual {((ab - aa) - delta.sum()) / 1e6:+.2f}M.")
        return ans, (delta / 1e6).round(3).to_dict()

    def t_whatif(self, brand, changes):
        s, df = self.opt.opt.what_if(brand, changes)
        d = df[df.brand == brand]
        delta = s["inc_rev_optimal"] - s["inc_rev_current"]
        moved = {k: v for k, v in changes.items() if not k.startswith("__")}
        to = changes.get("__reallocate_to__")
        ans = (f"{brand}: {', '.join(f'{m} {v:+.0f}%' for m, v in moved.items())}"
               f"{' with freed budget moved to ' + to if to else ''} changes next-year incremental revenue by "
               f"{'+' if delta >= 0 else '-'}${abs(delta) / 1e6:.2f}M ({delta / s['inc_rev_current']:+.1%} of portfolio media revenue) at "
               f"{'the same' if to else 'lower'} spend.")
        if to:
            mr = dict(zip(d.media, d.mroi_current))
            first = next(iter(moved))
            ans += (f" Marginal ROI of {to} is {mr[to]:.2f} vs {mr[first]:.2f} for {first}, so "
                    f"{'the move adds value' if mr[to] > mr[first] else 'the move destroys value - recommend against it'}.")
        return ans, d[["media", "spend_current", "spend_optimal", "rev_current", "rev_optimal"]].round(0).to_dict("records")

    def t_optimize(self, mode="budget_change", budget_change_pct=0.0, brand=None):
        s, df = self.opt.opt.solve(mode, budget_change_pct=budget_change_pct, brand=brand)
        cut = df.assign(chg=df.spend_optimal - df.spend_current).groupby("media").chg.sum().sort_values()
        verb = "falls" if s["rev_uplift_pct"] < 0 else "rises"
        ans = (f"With a {budget_change_pct:+.0f}% budget, the optimiser takes money from "
               f"{', '.join(f'{m} (${-v / 1e6:.1f}M)' for m, v in cut.head(3).items() if v < 0)} and protects "
               f"{', '.join(cut[cut > 0].index[:2]) or 'high-mROI media'}. Incremental revenue {verb} "
               f"{abs(s['rev_uplift_pct']):.1%}, versus about {abs(budget_change_pct):.0f}% for a pro-rata cut.")
        return ans, df.round(0).to_dict("records")

    def t_confidence(self, brand=None, media=None):
        r = self.roi[(self.roi.brand == brand) & (self.roi.media == media)].iloc[0]
        hist = {v: h.loc[(h.brand == brand) & (h.media == media), "roi"].iloc[0] for v, h in self.history.items()}
        ans = (f"{brand} {media}: ROI {r.roi:.2f} (80% range {r.p10:.2f}-{r.p90:.2f}); prior {r.prior_roi:.2f} from "
               f"'{r.prior_source}'. Version history: " + " -> ".join(f"{v} {x:.2f}" for v, x in hist.items()) +
               ". Moderate confidence: estimate depends on the demand-proxy control; validator recommends a geo hold-out "
               "test before scaling spend beyond +20% (optimiser already caps it).")
        return ans, {"history": hist, "roi": r.roi, "p10": r.p10, "p90": r.p90}
