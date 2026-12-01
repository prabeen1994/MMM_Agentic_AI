# Agentic MMX — prototype

Agents that shorten the Media-ROI (MMX) cycle for a multi-brand CPG company, on a fully synthetic
universe with a **known ground truth**, so every claim can be scored.

> Design rule: **agents decide *what* to do; deterministic code computes *the numbers*.**
> The LLM only ever returns small, schema-validated JSON (a mapping, a plan, a config change, a narrative).

## Run

```bash
pip install -r requirements.txt
python run_demo.py                 # offline, deterministic rule-based "MockLLM" (~1 min)
# optional: same flow with Claude doing the language tasks
pip install anthropic && export ANTHROPIC_API_KEY=... && python run_demo.py
```

Open-source model instead (data never leaves your machine), e.g. with Ollama:

```bash
ollama pull qwen2.5:14b-instruct          # or any instruct model with JSON mode
export MMX_LLM_BACKEND=open_source
export MMX_LLM_MODEL=qwen2.5:14b-instruct  # optional; this is the default
export MMX_LLM_BASE_URL=http://localhost:11434/v1   # vLLM: http://host:8000/v1, LM Studio: http://localhost:1234/v1
python run_demo.py
```
If the server is unreachable or returns invalid JSON, each call falls back to the rule-based backend and the run still completes.

Everything lands in `outputs/` (ADS, issue log, ROI by version, validation flags, changelog, response
curves, optimiser scenarios, Q&A transcript, full agent trace, `DEMO_REPORT.md`).

## Synthetic universe

Fictional *Northstar Consumer Co.*: 4 brands (GlowUp, SilkRoot = Hair Care; CrunchBite = Snacks; PureSip = Beverages)
× 3 sales channels (Modern Trade, General Trade, E-Commerce) × 6 media (TV, Digital Video, Social, Paid Search,
Retail Media, OOH) × 156 weeks. 8 raw files from 5 "vendors" with **13 planted data defects** and **3 planted
modelling traps** (search endogeneity, TV/DV collinearity, an unflagged stock-out). True ROIs live in
`data/truth/` and are never shown to the model.

## Code map

| File | Role | LLM? |
|---|---|---|
| `mmx/synth_data.py` | Synthetic data + defects + ground truth | – |
| `mmx/llm.py` | LLM contracts, prompts, MockLLM, ClaudeLLM (schema-validated, falls back) | ✔ |
| `mmx/agent_base.py` | Agent, trace, human-in-the-loop queue | – |
| `mmx/data_agents.py` | Profiler, SchemaMapper, DataQuality, Harmonizer, FeatureBuilder | ✔ (mapping, triage) |
| `mmx/transforms.py` | Adstock, Hill saturation | deterministic |
| `mmx/model.py` | Hierarchical MMM: ROI-space priors, partial pooling, MAP + bootstrap | deterministic |
| `mmx/model_agents.py` | ModelSpec, Validator, Feedback (incl. ROI-shopping guardrail) | ✔ (feedback parsing) |
| `mmx/optimizer.py` | Response curves + SLSQP optimiser (5 optimisation types) | deterministic |
| `mmx/insight_agents.py` | Optimizer agent (risk-adjusted bounds), Insight Q&A agent | ✔ (query planning) |
| `run_demo.py` | Orchestrator, scripted stakeholders, scorecard, outputs | – |

## Production upgrade path
MAP + bootstrap → full Bayesian posterior (PyMC-Marketing / NumPyro, same hierarchy & ROI priors);
orchestrator → LangGraph / Claude Agent SDK with persistent state; HITL queue → Teams/Slack approvals;
outputs → governed tables in the lakehouse; Insight agent → semantic layer over model outputs.
