"""
Modelling agents.

  ModelSpecAgent    proposes the initial spec from the ADS profile + benchmark library + DQ open items
  ValidatorAgent    deterministic diagnostics -> reasoned red/amber/green flags -> recommended config ops
  FeedbackAgent     business language -> structured config ops (LLM), then governed:
                      * experiment results become calibrated priors
                      * business events become dummies
                      * "I want ROI = X" without evidence -> sensitivity test, NOT a silent override
Every model version is a config diff with a changelog entry: fully reproducible and auditable.
"""
from __future__ import annotations
import copy
import numpy as np
import pandas as pd

from . import config as C
from .agent_base import Agent
from .model import ModelConfig, HierarchicalMMM


class ModelSpecAgent(Agent):
    name = "ModelSpec"

    def run(self, ads, profiles, dq_issues):
        self.log("plan", "Propose v1 spec: hierarchy, controls, media restrictions, priors from benchmark library")
        cfg = ModelConfig(version="v1")
        self.log("decision", "Hierarchy: Benchmark > Category > Brand > Brand x Sales channel; partial pooling of media ROI")
        self.log("decision", "Controls: trend, 2-harmonic seasonality, festive flag, regular-price index, promo depth, distribution")
        self.log("decision", "Retail Media restricted to E-Commerce equation (on-platform ads cannot drive offline shelves)")
        self.log("decision", "Priors in ROI space from benchmark library; adstock/saturation searched inside benchmark ranges")
        if any(p["role"] == "demand_proxy" for p in profiles.values()):
            self.log("finding", "Demand proxy (brand search interest) available - held as candidate control; "
                                "v1 is the benchmark spec, validator decides on evidence")
        open_items = [i for i in dq_issues if i["fix"] == "keep_and_flag_event"]
        for i in open_items:
            self.log("finding", f"Open DQ item {i['id']} carried into modelling: {i['evidence']}")
        cfg.changelog.append({"version": "v1", "by": self.name, "change": "Initial benchmark specification"})
        return cfg


class ValidatorAgent(Agent):
    name = "Validator"

    def run(self, model: HierarchicalMMM, dq_issues=None):
        self.log("plan", f"Validate {model.cfg.version}: fit, residuals, ROI guardrails, identifiability, uncertainty")
        roi = model.roi_table()
        diag = model.diagnostics()
        flags = []

        def flag(sev, check, scope, evidence, action, auto):
            f = {"version": model.cfg.version, "severity": sev, "check": check, "scope": scope,
                 "evidence": evidence, "action": action, "auto": auto}
            flags.append(f)
            self.log("finding", f"[{sev.upper()}] {check} - {scope}: {evidence} -> {action['op'] if action else 'none'}")

        # 1. fit & residual structure
        for r in diag.itertuples():
            if r.r2 < 0.85 or r.dw < 1.2 or r.max_abs_std_resid > 4.5:
                f = model.fits[r.brand][r.channel]
                res = (f["y"] - f["yhat"]) / (f["y"] - f["yhat"]).std()
                wk = pd.DatetimeIndex(model.weeks)[np.argsort(res)[:4]].sort_values()
                linked = [i["id"] for i in (dq_issues or []) if r.brand in i["evidence"] and r.channel in i["evidence"]
                          and i["fix"] == "keep_and_flag_event"]
                ev = (f"R2={r.r2:.2f}, DW={r.dw:.2f}, worst residuals {wk[0].date()}..{wk[-1].date()}"
                      + (f"; matches open data item {linked[0]}" if linked else ""))
                flag("red", "Poor fit / structured residuals", f"{r.brand} / {r.channel}", ev,
                     {"op": "ask_business", "question": f"What happened to {r.brand} in {r.channel} around {wk[0].date()}?"}, False)
        # 2. ROI guardrails (+ diagnosis of why)
        for r in roi.itertuples():
            lo, hi = C.ROI_GUARDRAILS[r.media]
            if r.roi > hi or r.roi < lo:
                if r.media == "Paid Search" and "search_interest" not in model.cfg.extra_controls:
                    a = model.ads[model.ads.brand == r.brand].groupby("week").search_interest.mean().values
                    c = np.corrcoef(model.spend[(r.brand, "Paid Search")], a)[0, 1]
                    flag("red", "ROI outside guardrail", f"{r.brand} / {r.media}",
                         f"ROI {r.roi:.2f} vs guardrail {lo}-{hi}; search spend correlates r={c:.2f} with organic search "
                         f"interest -> spend follows demand (endogeneity)",
                         {"op": "add_control", "variable": "search_interest"}, True)
                elif r.media == "Paid Search":
                    flag("red", "ROI outside guardrail", f"{r.brand} / {r.media}",
                         f"ROI {r.roi:.2f} still > {hi} after demand control; pooled prior {r.prior_roi:.2f} inflated by "
                         f"sister brands",
                         {"op": "set_prior", "brand": r.brand, "media": r.media, "roi_mean": C.BENCHMARKS[r.media]["roi_mean"],
                          "roi_sd": 0.5, "source": "validator: benchmark, un-pooled"}, True)
                else:
                    flag("amber", "ROI outside guardrail", f"{r.brand} / {r.media}", f"ROI {r.roi:.2f} vs {lo}-{hi}",
                         {"op": "ask_business", "question": "Is there evidence for this level?"}, False)
            elif r.media == "Paid Search" and r.roi > 1.25 * C.BENCHMARKS[r.media]["roi_mean"]:
                flag("amber", "Above benchmark", f"{r.brand} / {r.media}",
                     f"ROI {r.roi:.2f} vs benchmark {C.BENCHMARKS[r.media]['roi_mean']}; residual demand-capture risk",
                     {"op": "recommend_experiment", "design": "search geo hold-out (8 weeks, 20% of DMAs)"}, False)
        # 3. identifiability
        for b in C.BRANDS:
            cm = model.feature_correlation(b)
            for i, m1 in enumerate(C.MEDIA):
                for m2 in C.MEDIA[i + 1:]:
                    if abs(cm.loc[m1, m2]) > 0.85:
                        calibrated = any(model.brand_roi_prior[(b, m)][2] == "geo-lift experiment" for m in (m1, m2))
                        if calibrated:
                            flag("green", "Collinearity resolved", f"{b} / {m1} + {m2}",
                                 f"r={cm.loc[m1, m2]:.2f}; split anchored by experiment-calibrated prior", None, False)
                        else:
                            flag("amber", "Collinear media", f"{b} / {m1} + {m2}",
                                 f"r={cm.loc[m1, m2]:.2f}: always flighted together, split between them is prior-driven",
                                 {"op": "ask_business", "question": f"Any lift test / experiment for {b} {m1} or {m2}?"}, False)
        n_red = sum(f["severity"] == "red" for f in flags)
        self.log("result", f"{model.cfg.version}: {n_red} red, {sum(f['severity'] == 'amber' for f in flags)} amber flags; "
                           f"median R2 {diag.r2.median():.3f}, median OOS MAPE {diag.oos_mape.median():.1%}")
        return flags, roi, diag


class FeedbackAgent(Agent):
    name = "Feedback"

    def apply_ops(self, cfg: ModelConfig, ops, by):
        new = cfg.clone(f"v{int(cfg.version[1:]) + 1}")
        for op in ops:
            if op["op"] == "add_control" and op["variable"] not in new.extra_controls:
                new.extra_controls.append(op["variable"])
            elif op["op"] == "add_event_dummy":
                new.events.append({k: op[k] for k in ["brand", "channel", "start", "end", "label"]})
            elif op["op"] == "set_prior":
                new.roi_prior_overrides[(op["brand"], op["media"])] = {"mean": op["roi_mean"], "sd": op["roi_sd"],
                                                                       "source": op["source"]}
            elif op["op"] == "set_decay_range":
                new.decay_overrides[(op["brand"], op["media"])] = (op["low"], op["high"])
            new.changelog.append({"version": new.version, "by": by, "change": op})
            self.log("decision", f"{new.version} <- {op}")
        return new

    def interpret(self, text, cfg):
        self.log("plan", f"Interpret business feedback: \"{text}\"")
        out = self.llm.parse_feedback(text, {"version": cfg.version})
        if out.get("needs_clarification"):
            self.log("hitl", f"Needs clarification: {out['needs_clarification']}")
        return out

    def sensitivity_test(self, model: HierarchicalMMM, brand, media, wanted_roi):
        """Business wants ROI = X without evidence: show what the data says if we force it."""
        self.log("plan", f"No experimental evidence for {brand} {media} = {wanted_roi}; run sensitivity instead of overriding")
        m2 = copy.copy(model)
        m2.brand_roi_prior = dict(model.brand_roi_prior)
        m2.brand_roi_prior[(brand, media)] = (wanted_roi, 0.10, "sensitivity")
        m2.fits = dict(model.fits)
        m2.fits[brand] = m2._fit_brand(brand, model.sigma[brand])
        m2.boot = None
        base = model.roi_table().set_index(["brand", "media"]).loc[(brand, media)]
        forced = m2.roi_table().set_index(["brand", "media"]).loc[(brand, media)]
        sse = lambda mm: sum(((f["y"] - f["yhat"]) ** 2).sum() for f in mm.fits[brand].values())
        d_sse = sse(m2) / sse(model) - 1
        d0, d1 = model.diagnostics(), m2.diagnostics()
        oos0 = d0[d0.brand == brand].oos_mape.mean()
        oos1 = d1[d1.brand == brand].oos_mape.mean()
        res = {"brand": brand, "media": media, "wanted": wanted_roi, "current": base.roi, "forced_result": forced.roi,
               "fit_error_change": d_sse, "oos_mape_before": oos0, "oos_mape_after": oos1}
        verdict = ("data does not support it" if forced.roi < wanted_roi * 0.85 or d_sse > 0.03 else "data is compatible")
        self.log("result", f"Forcing prior {wanted_roi}: model lands at {forced.roi:.2f} (was {base.roi:.2f}), "
                           f"in-sample error +{d_sse:.1%}, OOS MAPE {oos0:.1%} -> {oos1:.1%}: {verdict}. "
                           f"Recommendation: keep {model.cfg.version}; design a TV geo-test to settle it.")
        res["verdict"] = verdict
        return res
