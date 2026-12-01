"""
Agentic MMX demo - end to end.

    python run_demo.py            # offline, deterministic MockLLM
    ANTHROPIC_API_KEY=... python run_demo.py   # same flow, Claude does the language tasks

Stages
  0  Generate synthetic universe (4 brands x 3 sales channels x 6 media x 156 weeks, 13 planted data defects)
  1  Data agents        raw vendor files -> ADS
  2  Modelling agents   spec -> fit -> validate -> (auto fix + business feedback) -> refit ... until clean
  3  Decision agents    ROI, response curves, optimisation scenarios
  4  Insight agent      natural-language Q&A grounded in tools
  5  Scorecard          recovery of the known ground truth
"""
import json
import os
import shutil
import time

import numpy as np
import pandas as pd

from mmx import config as C
from mmx.agent_base import Trace, HumanInTheLoop
from mmx.llm import get_llm
from mmx.synth_data import generate
from mmx.data_agents import (ProfilerAgent, SchemaMapperAgent, DataQualityAgent, HarmonizerAgent,
                             FeatureBuilderAgent, load_standardized)
from mmx.model import HierarchicalMMM
from mmx.model_agents import ModelSpecAgent, ValidatorAgent, FeedbackAgent
from mmx.optimizer import build_curves
from mmx.insight_agents import OptimizerAgent, InsightAgent

OUT = "outputs"
# Simulated stakeholders: in production these are approval cards in Teams/Slack or a review UI.
SCRIPTED_HUMAN = {
    "anomaly:SilkRoot:E-Commerce": "keep data unchanged; flag for brand team",
}
BRAND_TEAM_REPLIES = {
    "SilkRoot / E-Commerce": "Yes - SilkRoot had an Amazon stock-out on E-Commerce from 2025-05-05 to 2025-05-26. "
                             "Treat it as a stock-out event.",
    "CrunchBite / TV + Digital Video": "We ran a geo-lift test on CrunchBite Digital Video in 2025: ROI 1.05 "
                                      "(90% CI 0.85 - 1.25).",
}
PUSHBACK = "SilkRoot TV ROI feels low, the brand team believes it should be 1.5."
QUESTIONS = [
    "Which media gives SilkRoot the best return, and where are we over-spending?",
    "Why did PureSip E-Commerce revenue change in Q2 2025 vs Q2 2024?",
    "What happens if we cut CrunchBite TV by 20% and move it to Digital Video?",
    "If my total budget is cut by 10%, where should I take the money from?",
    "How much of GlowUp's 2025 revenue is driven by media vs base?",
    "How confident are we in the Paid Search ROI for GlowUp?",
]


def banner(t):
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    timings = {}
    llm = get_llm()
    trace = Trace()
    hitl = HumanInTheLoop(trace, SCRIPTED_HUMAN)
    print(f"LLM backend: {llm.name}")

    # ------------------------------------------------------------------ 0 data
    banner("STAGE 0  Synthetic universe")
    generate("data")
    print(f"  {len(C.BRANDS)} brands x {len(C.SALES_CHANNELS)} sales channels x {len(C.MEDIA)} media x {C.N_WEEKS} weeks; "
          f"8 raw files from 5 'vendors' written to data/raw")

    # ------------------------------------------------------------------ 1 data agents
    banner("STAGE 1  Data agents: raw files -> Analytical Dataset")
    t0 = time.time()
    profiles = ProfilerAgent(llm, trace, hitl).run("data/raw")
    maps = SchemaMapperAgent(llm, trace, hitl).run("data/raw")
    std = load_standardized("data/raw", maps)
    issues = DataQualityAgent(llm, trace, hitl).run(std)
    harm = HarmonizerAgent(llm, trace, hitl).run(std, issues, hitl.answers)
    ads, media, dictionary, recon = FeatureBuilderAgent(llm, trace, hitl).run(harm, "data/truth")
    timings["1_data_to_ADS_sec"] = time.time() - t0

    # ------------------------------------------------------------------ 2 modelling loop
    banner("STAGE 2  Modelling agents: spec -> fit -> validate -> iterate")
    t0 = time.time()
    spec, validator, fb = ModelSpecAgent(llm, trace, hitl), ValidatorAgent(llm, trace, hitl), FeedbackAgent(llm, trace, hitl)
    cfg = spec.run(ads, profiles, issues)
    versions, all_flags, history = {}, [], {}
    for it in range(4):
        print(f"\n  --- fitting {cfg.version} ---")
        model = HierarchicalMMM(ads, media, cfg).fit(bootstrap=40, log=lambda s: trace.log("ModelEngine", "tool", s))
        flags, roi, diag = validator.run(model, issues)
        versions[cfg.version] = (model, roi, diag)
        history[cfg.version] = roi
        all_flags += flags
        ops = []
        auto = {json.dumps(f["action"], sort_keys=True): f for f in flags if f["auto"] and f["action"]}
        if auto:
            ans = hitl.ask("Validator", f"auto:{cfg.version}", f"Apply {len(auto)} statistical fix(es) to {cfg.version}?",
                           [json.loads(k) for k in auto])
            if ans == "approve":
                ops += [json.loads(k) for k in auto]
        for f in flags:
            if f["action"] and f["action"]["op"] == "ask_business" and f["scope"] in BRAND_TEAM_REPLIES:
                reply = BRAND_TEAM_REPLIES[f["scope"]]
                trace.log("BrandTeam", "hitl", f"({f['scope']}) {reply}")
                ops += fb.interpret(reply, cfg)["ops"]
        if not ops:
            trace.log("Orchestrator", "decision", f"{cfg.version} accepted: no red flags, remaining ambers handled downstream")
            break
        cfg = fb.apply_ops(cfg, ops, by="Validator+BrandTeam")
    final_v = cfg.version
    model, roi, diag = versions[final_v]

    print("\n  --- business pushback (ROI-shopping guardrail) ---")
    pb = fb.interpret(PUSHBACK, model.cfg)
    sens = None
    for op in pb["ops"]:
        if op["op"] == "sensitivity_test":
            sens = fb.sensitivity_test(model, op["brand"], op["media"], op["roi"])
    timings["2_model_iterations_sec"] = time.time() - t0

    # ------------------------------------------------------------------ 3 decisions
    banner("STAGE 3  ROI, response curves, optimisation")
    t0 = time.time()
    curves, curve_df = build_curves(model)
    trace.log("Optimizer", "tool", f"Response curves fitted for {len(curves)} brand x media "
                                   f"(max Hill-fit error {max(c['fit_err'] for c in curves.values()):.2%})")
    final_flags = [f for f in all_flags if f["version"] == final_v]
    oa = OptimizerAgent(llm, trace, hitl)
    oa.build(curves, final_flags)
    scenarios, frontier = oa.run_scenarios()
    timings["3_optimisation_sec"] = time.time() - t0

    # ------------------------------------------------------------------ 4 insight Q&A
    banner("STAGE 4  Insight agent: natural-language Q&A")
    t0 = time.time()
    contrib = model.contributions()
    ia = InsightAgent(llm, trace, model, roi, contrib, oa, history)
    qa = [ia.ask(q) for q in QUESTIONS]
    timings["4_qa_avg_sec_per_question"] = (time.time() - t0) / len(QUESTIONS)

    # ------------------------------------------------------------------ 5 scorecard
    banner("STAGE 5  Scorecard vs ground truth")
    truth = pd.read_csv("data/truth/true_roi.csv")
    rec = []
    for v, h in history.items():
        j = h.merge(truth, on=["brand", "media"])
        ape = (j.roi / j.true_roi - 1).abs()
        srch = j[j.media == "Paid Search"]
        rec.append({"version": v, "roi_mae": (j.roi - j.true_roi).abs().mean(), "roi_median_ape": ape.median(),
                    "within_20pct": (ape <= 0.2).mean(), "search_roi_avg": srch.roi.mean(),
                    "search_true_avg": srch.true_roi.mean(),
                    "median_r2": versions[v][2].r2.median(), "median_oos_mape": versions[v][2].oos_mape.median()})
        print(f"  {v}: ROI median abs % error {ape.median():.1%}, {(ape <= .2).mean():.0%} of 24 ROIs within 20% of truth, "
              f"Search avg {srch.roi.mean():.2f} (truth {srch.true_roi.mean():.2f})")
    rec = pd.DataFrame(rec)
    for k, v in timings.items():
        print(f"  {k}: {v:.1f}")

    # ------------------------------------------------------------------ write outputs
    ads.to_csv(f"{OUT}/ads.csv", index=False)
    media.to_csv(f"{OUT}/ads_media_spend.csv", index=False)
    dictionary.to_csv(f"{OUT}/data_dictionary.csv", index=False)
    pd.DataFrame(issues).to_csv(f"{OUT}/dq_issue_log.csv", index=False)
    pd.DataFrame([(k, r, c) for k, mp in maps.items() for r, c in mp.items()],
                 columns=["kind", "raw", "canonical"]).to_csv(f"{OUT}/value_mappings.csv", index=False)
    pd.DataFrame(hitl.log).to_csv(f"{OUT}/hitl_log.csv", index=False)
    pd.DataFrame(all_flags).assign(action=lambda d: d.action.astype(str)).to_csv(f"{OUT}/validation_flags.csv", index=False)
    for v, (_, r, d) in versions.items():
        r.to_csv(f"{OUT}/roi_{v}.csv", index=False)
        d.to_csv(f"{OUT}/diagnostics_{v}.csv", index=False)
    with open(f"{OUT}/model_changelog.json", "w") as f:
        json.dump(model.cfg.changelog, f, indent=1, default=str)
    contrib.to_csv(f"{OUT}/decomposition_weekly.csv", index=False)
    curve_df.to_csv(f"{OUT}/response_curves.csv", index=False)
    pd.DataFrame([dict(s, scenario=k) for k, (s, _) in scenarios.items()]).to_csv(f"{OUT}/optimizer_scenarios.csv", index=False)
    pd.concat([df.assign(scenario=k) for k, (_, df) in scenarios.items()]).to_csv(f"{OUT}/optimizer_allocations.csv", index=False)
    frontier.to_csv(f"{OUT}/efficient_frontier.csv", index=False)
    rec.to_csv(f"{OUT}/roi_recovery_scorecard.csv", index=False)
    with open(f"{OUT}/qa_transcript.json", "w") as f:
        json.dump(qa, f, indent=1, default=str)
    trace.to_json(f"{OUT}/agent_trace.json")

    deck = build_deck_data(ads, issues, maps, hitl, versions, history, truth, rec, final_v, model, contrib, curve_df,
                           curves, scenarios, frontier, qa, sens, timings, recon, all_flags, oa)
    with open(f"{OUT}/deck_data.json", "w") as f:
        json.dump(deck, f, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    write_report(deck)
    print(f"\nOutputs written to ./{OUT}  ({len(os.listdir(OUT))} files, {len(trace.events)} agent trace events)")


def build_deck_data(ads, issues, maps, hitl, versions, history, truth, rec, final_v, model, contrib, curve_df, curves,
                    scenarios, frontier, qa, sens, timings, recon, flags, oa):
    roi = versions[final_v][1].merge(truth, on=["brand", "media"])
    d = {"final_version": final_v, "timings": timings, "recon": recon}
    d["issues"] = [{k: i[k] for k in ("id", "check", "source", "severity", "evidence", "fix", "decision", "rows")} for i in issues]
    d["mapping_stats"] = {k: {"raw": len(v), "canonical": len({x for x in v.values() if x})} for k, v in maps.items()}
    d["hitl"] = hitl.log
    d["recovery"] = rec.to_dict("records")
    d["roi_final"] = roi[["brand", "media", "spend", "roi", "p10", "p90", "true_roi", "profit_roi", "decay", "halfsat",
                          "prior_roi", "prior_source"]].to_dict("records")
    d["roi_versions"] = {v: h[["brand", "media", "roi"]].to_dict("records") for v, h in history.items()}
    d["diag"] = {v: x[2].to_dict("records") for v, x in versions.items()}
    d["flags"] = [{k: (str(v) if k == "action" else v) for k, v in f.items()} for f in flags]
    d["changelog"] = model.cfg.changelog
    # weekly fit example (SilkRoot E-Commerce: v1 vs final) and a decomposition example
    f1 = versions["v1"][0].fits["SilkRoot"]["E-Commerce"]
    fF = model.fits["SilkRoot"]["E-Commerce"]
    d["fit_example"] = {"weeks": [str(w)[:10] for w in model.weeks], "actual": f1["y"].tolist(),
                        "fitted_v1": f1["yhat"].tolist(), "fitted_final": fF["yhat"].tolist()}
    dec = []
    for b in C.BRANDS:
        c = contrib[(contrib.brand == b) & (contrib.week.dt.year == 2025)]
        rev = lambda col: float((c[col] * c.net_price).sum()) if col in c else 0.0
        row = {"brand": b, "actual": float((c.actual * c.net_price).sum()), "Base": rev("base"),
               "Price+Promo+Dist": rev("price") + rev("promo") + rev("distribution"),
               "Organic demand": rev("search_interest")}
        ev = [x for x in c.columns if x.startswith("event:")]
        row["Events"] = float(sum((c[x] * c.net_price).sum() for x in ev))
        for m in C.MEDIA:
            row[m] = rev(m)
        dec.append(row)
    d["decomp_2025"] = dec
    d["curves"] = curve_df[curve_df.brand == "CrunchBite"].to_dict("records")
    d["scenarios"] = {k: s for k, (s, _) in scenarios.items()}
    d["alloc_S2"] = list(scenarios.values())[1][1].to_dict("records")
    d["alloc_S3"] = list(scenarios.values())[2][1].to_dict("records")
    d["frontier"] = frontier.to_dict("records")
    d["qa"] = [{k: q[k] for k in ("question", "tool", "args", "answer")} for q in qa]
    d["sensitivity"] = sens
    d["risk_bounds"] = [f"{b}/{m}" for (b, m) in oa.bounds]
    d["corr_crunchbite"] = model.feature_correlation("CrunchBite").round(2).to_dict()
    return d


def write_report(d):
    L = ["# Agentic MMX demo - run report\n", f"Final model version: **{d['final_version']}**\n",
         "## Data quality issues detected and resolved\n", "| ID | Check | Source | Evidence | Fix | Decision |", "|---|---|---|---|---|---|"]
    L += [f"| {i['id']} | {i['check']} | {i['source']} | {i['evidence']} | {i['fix']} | {i['decision']} |" for i in d["issues"]]
    L += ["\n## Model version history\n", "| Version | ROI median abs % error | ROIs within 20% | Search ROI (truth) | Median R2 | Median OOS MAPE |",
          "|---|---|---|---|---|---|"]
    L += [f"| {r['version']} | {r['roi_median_ape']:.1%} | {r['within_20pct']:.0%} | {r['search_roi_avg']:.2f} ({r['search_true_avg']:.2f}) | "
          f"{r['median_r2']:.3f} | {r['median_oos_mape']:.1%} |" for r in d["recovery"]]
    L += ["\n## Changelog\n"] + [f"- {c['version']} ({c['by']}): {c['change']}" for c in d["changelog"]]
    L += ["\n## Optimisation scenarios\n", "| Scenario | Spend $M | Inc. revenue $M | Change |", "|---|---|---|---|"]
    L += [f"| {k} | {s['spend_current'] / 1e6:.1f} -> {s['spend_optimal'] / 1e6:.1f} | {s['inc_rev_current'] / 1e6:.1f} -> "
          f"{s['inc_rev_optimal'] / 1e6:.1f} | {s['rev_uplift_pct']:+.1%} |" for k, s in d["scenarios"].items()]
    L += ["\n## Insight agent Q&A\n"] + [f"**Q: {q['question']}**  \n_tool: {q['tool']}_  \n{q['answer']}\n" for q in d["qa"]]
    if d["sensitivity"]:
        s = d["sensitivity"]
        L += ["\n## Business pushback handled by sensitivity test\n",
              f"Requested {s['brand']} {s['media']} ROI = {s['wanted']}. Current {s['current']:.2f}; forcing the prior gives "
              f"{s['forced_result']:.2f}, fit error {s['fit_error_change']:+.1%}, OOS MAPE {s['oos_mape_before']:.1%} -> "
              f"{s['oos_mape_after']:.1%}. Verdict: {s['verdict']}."]
    with open(f"{OUT}/DEMO_REPORT.md", "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
