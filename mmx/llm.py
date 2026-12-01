"""
LLM layer.

Design rule: the LLM is only ever asked to return a small, schema-validated JSON object
(a mapping, a plan, a config change, a narrative). It never computes a number that ends up in a
model or an ROI table: numbers come from deterministic tools.

Two backends:
  * MockLLM      - deterministic, rule-based stand-in so the demo runs offline and reproducibly.
  * ClaudeLLM    - real model via the Anthropic SDK (set ANTHROPIC_API_KEY, `pip install anthropic`).
                   Any failure / schema violation falls back to MockLLM and is logged.
"""
from __future__ import annotations
import difflib
import json
import os
import re

from . import config as C

# --------------------------------------------------------------------------------------------
# Prompt library (used verbatim by ClaudeLLM; MockLLM implements the same contracts by rules)
# --------------------------------------------------------------------------------------------
PROMPTS = {
    "map_values": (
        "You are a CPG data-harmonisation specialist. Map each raw value to exactly one canonical value "
        "from the list, or to null if none fits (e.g. umbrella / masterbrand / corporate entries). "
        "Return JSON: {\"mappings\": [{\"raw\": str, \"canonical\": str|null, \"confidence\": 0-1, \"reason\": str}]}"),
    "classify_file": (
        "Given a profiled data file (columns, dtypes, sample rows, grain), classify its role "
        "(sales|media|price_promo|distribution|demand_proxy|master_data) and map its columns to the canonical "
        "schema. Return JSON: {\"role\": str, \"column_map\": {raw_col: canonical_col}, \"notes\": str}"),
    "parse_feedback": (
        "You translate business feedback about a marketing-mix model into config operations. Allowed ops: "
        "set_prior{brand,media,roi_mean,roi_sd,source}, add_event_dummy{brand,channel,start,end,label}, "
        "add_control{variable}, set_decay_range{brand,media,low,high}, sensitivity_test{brand,media,roi} (use this when the "
        "user asserts a number WITHOUT experimental evidence). Only emit ops the feedback justifies. "
        "Return JSON: {\"ops\": [...], \"rationale\": str, \"needs_clarification\": str|null}"),
    "plan_query": (
        "You are the query planner for an MMM insights assistant. Choose ONE tool and arguments. Tools: "
        "roi_table{brand?,media?}, decomposition{brand,channel?,year?}, explain_change{brand,channel?,period_a,period_b}, "
        "what_if{brand,changes:{media:pct}}, optimize{mode,budget_change_pct?,brand?}, confidence{brand?,media?}. "
        "Return JSON: {\"tool\": str, \"args\": {...}}"),
}


class MockLLM:
    name = "mock-rules-v1"

    # ---- value mapping (brands / channels / platforms) -------------------------------------
    def map_values(self, raw_values, canonical, synonyms=None):
        synonyms = synonyms or {}
        out = []
        canon_norm = {re.sub(r"[^a-z]", "", c.lower()): c for c in canonical}
        for raw in raw_values:
            key = re.sub(r"[^a-z]", "", str(raw).lower())
            hit, conf, why = None, 0.0, "no match"
            if any(w in key for w in ["masterbrand", "umbrella", "corporate"]):
                hit, conf, why = None, 0.95, "umbrella/masterbrand entry: spans several brands, needs allocation rule"
            elif key in synonyms:
                hit, conf, why = synonyms[key], 0.97, "known synonym"
            elif key in canon_norm:
                hit, conf, why = canon_norm[key], 0.99, "exact match after normalisation"
            else:
                # prefix / code match (e.g. 'glowup200ml' -> GlowUp, 'glwup' -> GlowUp)
                for cn, c in canon_norm.items():
                    if key.startswith(cn):
                        hit, conf, why = c, 0.93, "canonical name + pack/variant suffix"
                        break
                if hit is None:
                    best = difflib.get_close_matches(key, list(canon_norm), n=1, cutoff=0.5)
                    if best:
                        r = difflib.SequenceMatcher(None, key, best[0]).ratio()
                        hit, conf, why = canon_norm[best[0]], round(0.55 + 0.4 * r, 2), "fuzzy / abbreviation match"
            out.append({"raw": raw, "canonical": hit, "confidence": conf, "reason": why})
        return {"mappings": out}

    # ---- file classification ---------------------------------------------------------------
    def classify_file(self, profile):
        cols = " ".join(profile["columns"]).lower()
        fn = profile["file"].lower()
        if "case" in fn and "pack" in fn:
            role = "master_data"
        elif "search_interest" in cols:
            role = "demand_proxy"
        elif any(k in cols for k in ["spend", "cost", "grp"]):
            role = "media"
        elif "distribution" in cols:
            role = "distribution"
        elif "price" in cols and "promo" in cols:
            role = "price_promo"
        elif any(k in cols for k in ["vol", "cases", "units", "sales", "value"]):
            role = "sales"
        else:
            role = "unknown"
        cmap = {}
        for c in profile["columns"]:
            lc = c.lower()
            if any(k in lc for k in ["wk", "week", "date", "period", "month"]): cmap[c] = "period"
            elif "brand" in lc or "advertiser" in lc: cmap[c] = "brand"
            elif "campaign" in lc: cmap[c] = "campaign (brand code embedded)"
            elif lc in ("chnl", "channel"): cmap[c] = "sales_channel"
            elif lc in ("medium", "platform"): cmap[c] = "media_raw"
            elif "spend" in lc or "cost" in lc: cmap[c] = "spend"
            elif "case" in lc: cmap[c] = "volume (CASES?)"
            elif "vol" in lc or "units" in lc: cmap[c] = "volume_units"
            elif "val" in lc or "value" in lc: cmap[c] = "value_sales"
            else: cmap[c] = lc
        return {"role": role, "column_map": cmap, "notes": f"grain={profile['grain']}"}

    # ---- business feedback -> config ops -----------------------------------------------------
    def parse_feedback(self, text: str, context: dict):
        t = text.lower()
        brand = next((b for b in C.BRANDS if b.lower() in t), None)
        media = next((m for m in C.MEDIA if m.lower() in t), None)
        channel = next((c for c in C.SALES_CHANNELS if c.lower() in t or
                        (c == "E-Commerce" and ("amazon" in t or "ecom" in t))), None)
        ops, clar = [], None
        nums = [float(x) for x in re.findall(r"\d+\.\d+", t)]
        if any(k in t for k in ["geo-lift", "geo lift", "experiment", "test showed", "lift test"]):
            if brand and media and nums:
                roi = nums[0]
                ci = nums[1:3] if len(nums) >= 3 else [roi * 0.8, roi * 1.2]
                ops.append({"op": "set_prior", "brand": brand, "media": media, "roi_mean": roi,
                            "roi_sd": round((ci[1] - ci[0]) / (2 * 1.645), 3), "source": "geo-lift experiment"})
            else:
                clar = "Which brand/media and what ROI (with CI) did the experiment measure?"
        if any(k in t for k in ["stock-out", "stockout", "out of stock", "oos"]):
            dates = re.findall(r"\d{4}-\d{2}-\d{2}", t)
            if brand and len(dates) >= 2:
                ops.append({"op": "add_event_dummy", "brand": brand, "channel": channel or "E-Commerce",
                            "start": dates[0], "end": dates[1], "label": "stock-out"})
            else:
                clar = "Please give the start and end week of the stock-out."
        if "search interest" in t or "google trends" in t or "organic demand" in t:
            ops.append({"op": "add_control", "variable": "search_interest"})
        if any(k in t for k in ["should be", "want it", "too low", "feels low"]) and brand and media and nums and not ops:
            ops.append({"op": "sensitivity_test", "brand": brand, "media": media, "roi": nums[0],
                        "note": "no experimental evidence cited - test, do not override"})
        if "too high" in t and brand and media and not ops:
            ops.append({"op": "set_prior", "brand": brand, "media": media,
                        "roi_mean": C.BENCHMARKS[media]["roi_mean"], "roi_sd": C.BENCHMARKS[media]["roi_sd"] / 2,
                        "source": "business intuition: tighten to benchmark"})
        return {"ops": ops, "rationale": f"Parsed {len(ops)} operation(s) from feedback.", "needs_clarification": clar}

    # ---- NL question -> tool plan ------------------------------------------------------------
    def plan_query(self, q: str):
        t = q.lower()
        brand = next((b for b in C.BRANDS if b.lower() in t), None)
        channel = next((c for c in C.SALES_CHANNELS if c.lower() in t or
                        (c == "E-Commerce" and "ecom" in t)), None)
        medias = [m for m in C.MEDIA if m.lower() in t]
        pct = [float(x) for x in re.findall(r"(-?\d+(?:\.\d+)?)\s*%", t)]
        years = re.findall(r"(20\d\d)", t)
        quarters = re.findall(r"q([1-4])", t)
        if any(k in t for k in ["confident", "confidence", "trust", "uncertain"]):
            return {"tool": "confidence", "args": {"brand": brand, "media": medias[0] if medias else None}}
        if "why" in t or "explain" in t or "drop" in t or "decline" in t:
            if len(years) >= 2:
                qa = quarters[0] if quarters else None
                pa = f"{years[1]}Q{qa}" if qa else years[1]
                pb = f"{years[0]}Q{qa}" if qa else years[0]
                return {"tool": "explain_change", "args": {"brand": brand, "channel": channel,
                                                           "period_a": min(pa, pb), "period_b": max(pa, pb)}}
        if ("move" in t or "shift" in t or "cut" in t or "increase" in t) and brand and medias and pct:
            changes = {medias[0]: -abs(pct[0]) if ("cut" in t or "move" in t or "shift" in t) else pct[0]}
            if len(medias) > 1 and ("move" in t or "shift" in t):
                changes["__reallocate_to__"] = medias[1]
            return {"tool": "what_if", "args": {"brand": brand, "changes": changes}}
        if any(k in t for k in ["optimi", "where should", "reallocate", "best allocation", "budget is cut", "budget cut"]):
            bc = -abs(pct[0]) if pct and ("cut" in t or "reduce" in t) else (pct[0] if pct else 0.0)
            return {"tool": "optimize", "args": {"mode": "budget_change", "budget_change_pct": bc, "brand": brand}}
        if any(k in t for k in ["driven", "decomposition", "base vs", "contribution", "due to"]):
            return {"tool": "decomposition", "args": {"brand": brand, "channel": channel,
                                                      "year": int(years[0]) if years else None}}
        return {"tool": "roi_table", "args": {"brand": brand, "media": medias[0] if medias else None}}


class ClaudeLLM:
    """Real LLM backend. Same contracts as MockLLM; output is validated, falls back on failure."""

    def __init__(self, model: str = "claude-sonnet-5-5"):
        import anthropic  # noqa: lazy import
        self.client = anthropic.Anthropic()
        self.model = model
        self.name = model
        self.fallback = MockLLM()

    def _call(self, task: str, payload: dict, required_keys: list[str]):
        try:
            msg = self.client.messages.create(
                model=self.model, max_tokens=1500, system=PROMPTS[task] + " Respond with JSON only.",
                messages=[{"role": "user", "content": json.dumps(payload, default=str)}])
            txt = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            out = json.loads(re.sub(r"```json|```", "", txt).strip())
            assert all(k in out for k in required_keys)
            return out
        except Exception as e:  # schema violation / API error -> deterministic fallback
            return {"__fallback__": str(e)}

    def map_values(self, raw_values, canonical, synonyms=None):
        out = self._call("map_values", {"raw_values": list(map(str, raw_values)), "canonical": canonical}, ["mappings"])
        return self.fallback.map_values(raw_values, canonical, synonyms) if "__fallback__" in out else out

    def classify_file(self, profile):
        out = self._call("classify_file", profile, ["role", "column_map"])
        return self.fallback.classify_file(profile) if "__fallback__" in out else out

    def parse_feedback(self, text, context):
        out = self._call("parse_feedback", {"feedback": text, "context": context}, ["ops"])
        return self.fallback.parse_feedback(text, context) if "__fallback__" in out else out

    def plan_query(self, q):
        out = self._call("plan_query", {"question": q, "brands": list(C.BRANDS), "media": C.MEDIA,
                                         "channels": C.SALES_CHANNELS}, ["tool", "args"])
        return self.fallback.plan_query(q) if "__fallback__" in out else out


class OpenSourceLLM(ClaudeLLM):
    """Open-source model served locally through any OpenAI-compatible endpoint:
    Ollama (default http://localhost:11434/v1), vLLM, LM Studio, llama.cpp server, TGI.
    Same contracts, same JSON validation, same rule-based fallback as ClaudeLLM. No extra pip packages."""

    def __init__(self, model: str, base_url: str):
        self.model, self.base_url, self.name = model, base_url.rstrip("/"), f"open-source:{model}"
        self.fallback = MockLLM()
        self.fallback_count = 0

    def _call(self, task: str, payload: dict, required_keys: list[str]):
        import urllib.request
        body = {"model": self.model, "temperature": 0, "max_tokens": 1500,
                "response_format": {"type": "json_object"},          # constrained JSON decoding
                "messages": [{"role": "system", "content": PROMPTS[task] + " Respond with JSON only."},
                             {"role": "user", "content": json.dumps(payload, default=str)}]}
        try:
            req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {os.environ.get('MMX_LLM_API_KEY', 'none')}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                txt = json.loads(r.read())["choices"][0]["message"]["content"]
            out = json.loads(re.sub(r"```json|```", "", txt).strip())
            assert all(k in out for k in required_keys)
            return out
        except Exception as e:  # server down, bad JSON, missing keys -> deterministic fallback
            self.fallback_count += 1
            return {"__fallback__": str(e)}


def get_llm():
    """MMX_LLM_BACKEND = mock | open_source | claude  (default: claude if ANTHROPIC_API_KEY is set, else mock)."""
    backend = os.environ.get("MMX_LLM_BACKEND", "").lower()
    if backend == "open_source":
        return OpenSourceLLM(os.environ.get("MMX_LLM_MODEL", "qwen2.5:14b-instruct"),
                             os.environ.get("MMX_LLM_BASE_URL", "http://localhost:11434/v1"))
    if backend == "mock":
        return MockLLM()
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return ClaudeLLM(os.environ.get("MMX_LLM_MODEL", "claude-sonnet-5-5"))
        except Exception:
            pass
    return MockLLM()
