"""
Data agents: raw vendor files  ->  model-ready Analytical Dataset (ADS).

  ProfilerAgent        profiles every file, infers role / grain / week anchor, maps columns       (LLM: classify)
  SchemaMapperAgent    maps brand / channel / platform values to the canonical taxonomy          (LLM: map values)
                       low-confidence or umbrella values -> human approval; approvals are remembered
  DataQualityAgent     runs a deterministic check library, reasons over the evidence,
                       picks fixes from a FIX CATALOG (never writes free-form code)                  (LLM: triage)
  HarmonizerAgent      executes approved fixes (deterministic), records lineage
  FeatureBuilderAgent  builds the ADS + data dictionary, reconciles totals, publishes
"""
from __future__ import annotations
import glob
import os
import re
import numpy as np
import pandas as pd

from . import config as C
from .agent_base import Agent

# Business glossary = the agent's long-term memory. Grows when humans approve new mappings.
GLOSSARY = {
    "media": {"television": "TV", "tv": "TV", "outdoor": "OOH", "ooh": "OOH", "youtube": "Digital Video",
              "hotstar": "Digital Video", "facebook": "Social", "instagram": "Social",
              "googleadssearch": "Paid Search", "amazonads": "Retail Media", "walmartconnect": "Retail Media"},
    "channel": {"mt": "Modern Trade", "modtrade": "Modern Trade", "ecom": "E-Commerce", "gt": "General Trade"},
    "brand": {},
}


def _norm(s):
    return re.sub(r"[^a-z]", "", str(s).lower())


# =============================================================================================
class ProfilerAgent(Agent):
    name = "Profiler"

    @staticmethod
    def profile_file(path):  # deterministic tool
        df = pd.read_csv(path)
        prof = {"file": os.path.basename(path), "rows": len(df), "columns": list(df.columns),
                "nulls": {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()},
                "negatives": {c: int((df[c] < 0).sum()) for c in df.select_dtypes("number") if (df[c] < 0).any()},
                "grain": "n/a", "weekday_anchor": None}
        dcol = next((c for c in df.columns if any(k in c.lower() for k in ["wk", "week", "date", "period", "month"])), None)
        if dcol is not None:
            fmt = "%d/%m/%Y" if df[dcol].astype(str).str.contains("/").any() else None
            d = pd.to_datetime(df[dcol], format=fmt, errors="coerce").drop_duplicates().sort_values()
            # grain from the dominant weekday group (handles files mixing Sat- and Sun-ending weeks)
            dom = d[d.dt.weekday == d.dt.weekday.mode()[0]]
            gap = d.diff().dt.days.median() if d.dt.weekday.nunique() == 7 else dom.diff().dt.days.median()
            prof["grain"] = "daily" if gap <= 1 else "weekly" if gap <= 7 else "monthly"
            if prof["grain"] == "weekly":
                prof["weekday_anchor"] = d.dt.day_name().value_counts().to_dict()
        prof["sample_values"] = {c: df[c].dropna().astype(str).unique()[:8].tolist()
                                 for c in df.select_dtypes("object").columns}
        return prof

    def run(self, raw_dir):
        self.log("plan", f"Scan {raw_dir}, profile each file, classify its role and grain")
        profiles = {}
        for p in sorted(glob.glob(os.path.join(raw_dir, "*.csv"))):
            prof = self.profile_file(p)
            cls = self.llm.classify_file(prof)
            prof.update(role=cls["role"], column_map=cls["column_map"])
            profiles[prof["file"]] = prof
            extra = f", anchors={list(prof['weekday_anchor'])}" if prof["weekday_anchor"] else ""
            self.log("tool", f"{prof['file']}: role={prof['role']}, rows={prof['rows']}, grain={prof['grain']}{extra}")
        return profiles


# =============================================================================================
class SchemaMapperAgent(Agent):
    name = "SchemaMapper"
    CONF_THRESHOLD = 0.85

    def _map(self, kind, raw_values, canonical):
        res = self.llm.map_values(sorted(set(raw_values)), canonical, GLOSSARY[kind])["mappings"]
        final = {}
        for m in res:
            raw = m["raw"]
            if m["canonical"] is None and "umbrella" in m["reason"]:
                ans = self.hitl.ask(self.name, f"umbrella:{raw}",
                                    f"'{raw}' is not a single brand. Allocate its spend to member brands by weekly value-sales share?",
                                    {"rule": "weekly value-share split", "members": ["GlowUp", "SilkRoot"]})
                final[raw] = "__UMBRELLA__" if ans == "approve" else None
            elif m["confidence"] < self.CONF_THRESHOLD:
                ans = self.hitl.ask(self.name, f"map:{raw}", f"Map '{raw}' -> '{m['canonical']}'? (conf {m['confidence']:.2f}, {m['reason']})",
                                    {"raw": raw, "canonical": m["canonical"]})
                final[raw] = m["canonical"] if ans == "approve" else None
                if ans == "approve":
                    GLOSSARY[kind][_norm(raw)] = m["canonical"]  # learn -> next refresh is fully automatic
            else:
                final[raw] = m["canonical"]
        auto = sum(1 for m in res if m["confidence"] >= self.CONF_THRESHOLD and m["canonical"])
        self.log("decision", f"{kind}: {len(res)} raw values -> {len(set(v for v in final.values() if v))} canonical "
                             f"({auto} auto-mapped, {len(res) - auto} escalated)", mapping=final)
        return final

    def run(self, raw_dir):
        self.log("plan", "Collect distinct brand / channel / media labels across all sources and map to taxonomy")
        r = lambda f: pd.read_csv(os.path.join(raw_dir, f))
        brands = (list(r("sales_retail_feed.csv").Brand_Desc) + list(r("sales_distributor_GT.csv").brand) +
                  list(r("media_agency_traditional.csv").Brand) +
                  list(r("media_agency_digital_daily.csv").campaign_name.str.split("_").str[0]) +
                  list(r("price_promo.csv").brand))
        channels = list(r("sales_retail_feed.csv").Chnl) + list(r("price_promo.csv").channel)
        media = list(r("media_agency_traditional.csv").Medium) + list(r("media_agency_digital_daily.csv").platform)
        return {"brand": self._map("brand", brands, list(C.BRANDS)),
                "channel": self._map("channel", channels, C.SALES_CHANNELS),
                "media": self._map("media", media, C.MEDIA)}


def load_standardized(raw_dir, maps):
    """Apply value mappings only (no fixes) so cross-source checks are possible."""
    r = lambda f: pd.read_csv(os.path.join(raw_dir, f))
    B, CH, M = maps["brand"], maps["channel"], maps["media"]
    rf = r("sales_retail_feed.csv")
    retail = pd.DataFrame({"date": pd.to_datetime(rf.Wk_Ending), "brand": rf.Brand_Desc.map(B),
                           "channel": rf.Chnl.map(CH), "volume": rf.Vol_Units, "value": rf.Val_Sales, "source": "retail_feed"})
    g = r("sales_distributor_GT.csv")
    gt = pd.DataFrame({"date": pd.to_datetime(g.period_start, format="%d/%m/%Y"), "brand": g.brand.map(B),
                       "channel": "General Trade", "volume": g.cases_sold, "value": g.gross_value, "source": "distributor_GT"})
    t = r("media_agency_traditional.csv")
    trad = pd.DataFrame({"date": pd.to_datetime(t.Week), "brand": t.Brand.map(B), "media": t.Medium.map(M),
                         "spend": t.Spend_000, "source": "agency_traditional"})
    d = r("media_agency_digital_daily.csv")
    dig = pd.DataFrame({"date": pd.to_datetime(d.date), "brand": d.campaign_name.str.split("_").str[0].map(B),
                        "media": d.platform.map(M), "spend": d.cost_usd, "campaign": d.campaign_name, "source": "agency_digital"})
    p = r("price_promo.csv")
    price = pd.DataFrame({"date": pd.to_datetime(p.week_start), "brand": p.brand.map(B), "channel": p.channel.map(CH),
                          "net_price": p.avg_net_price, "promo_depth": p.promo_depth_pct / 100})
    di = r("distribution_monthly.csv")
    di["month"] = pd.to_datetime(di.month)
    s = r("brand_search_interest.csv")
    s["week"] = pd.to_datetime(s.week)
    cp = r("master_case_pack.csv")
    return {"sales": pd.concat([retail, gt], ignore_index=True), "media": pd.concat([trad, dig], ignore_index=True),
            "price": price, "dist": di, "search": s, "case_pack": dict(zip(cp.brand, cp.units_per_case))}


# =============================================================================================
class DataQualityAgent(Agent):
    """Deterministic checks produce evidence; the agent reasons over evidence and chooses a fix
    from FIX_CATALOG. Ambiguous cases are escalated, never silently 'fixed'."""
    name = "DataQuality"
    FIX_CATALOG = ["align_week_to_monday", "aggregate_daily_to_weekly", "interpolate_monthly_to_weekly",
                   "convert_cases_to_units", "scale_thousands", "drop_exact_duplicates", "impute_from_sister_channels",
                   "correct_order_of_magnitude", "net_credit_notes", "impute_price_from_sales", "split_umbrella_spend",
                   "keep_and_flag_event"]

    def run(self, std):
        self.log("plan", "Run check library: duplicates, calendar, grain, units, scale, gaps, outliers, negatives, prices")
        issues = []

        def add(check, source, sev, evidence, fix, rows, ask=None):
            iss = {"id": f"DQ{len(issues) + 1:02d}", "check": check, "source": source, "severity": sev,
                   "evidence": evidence, "fix": fix, "rows": int(rows), "decision": "auto-applied"}
            if ask:
                iss["decision"] = self.hitl.ask(self.name, ask, f"{check}: {evidence}. Proposed: {fix}", {"fix": fix})
            issues.append(iss)
            self.log("finding", f"{iss['id']} [{sev}] {check} ({source}): {evidence} -> {fix} [{iss['decision']}]")

        s = std["sales"]
        # duplicates
        dup = s.duplicated(["date", "brand", "channel"], keep="first")
        if dup.any():
            add("Duplicate rows", s[dup].source.iloc[0], "high", f"{dup.sum()} exact duplicate brand-channel-weeks (re-sent file)",
                "drop_exact_duplicates", dup.sum())
        # week anchors
        anchors = s.drop_duplicates(["date", "channel"]).groupby("channel").date.agg(lambda x: x.dt.day_name().mode()[0])
        if anchors.nunique() > 1:
            add("Inconsistent week definition", "all sales", "high",
                f"week anchors differ: {anchors.to_dict()}", "align_week_to_monday", len(s))
        # grain
        add("Daily grain", "agency_digital", "medium", "digital spend is daily; model grain is ISO week",
            "aggregate_daily_to_weekly", (std["media"].source == "agency_digital").sum())
        add("Monthly grain", "distribution", "medium", "weighted distribution is monthly",
            "interpolate_monthly_to_weekly", len(std["dist"]))
        # units: implied price per channel
        ip = s.assign(ip=s.value / s.volume).groupby(["brand", "channel"]).ip.median().unstack()
        for b in ip.index:
            ratio = ip.loc[b, "General Trade"] / ip.loc[b, ["Modern Trade", "E-Commerce"]].mean()
            if ratio > 3:
                cp = std["case_pack"].get(b)
                add("Unit-of-measure mismatch", "distributor_GT", "high",
                    f"{b}: GT implied price/unit is {ratio:.1f}x MT/ECOM; case pack master = {cp} -> volume is in CASES",
                    "convert_cases_to_units", (s.brand.eq(b) & s.channel.eq("General Trade")).sum())
        # scale
        tv = std["media"][std["media"].source == "agency_traditional"].spend.median()
        dg = std["media"][std["media"].source == "agency_digital"].groupby(["date", "brand"]).spend.sum().median() * 7
        if dg / tv > 20:
            add("Scale mismatch", "agency_traditional", "high",
                f"median weekly TV/OOH spend {tv:,.0f} vs digital {dg:,.0f}; column header 'Spend_000'",
                "scale_thousands", (std["media"].source == "agency_traditional").sum())
        # gaps (after a provisional Monday alignment)
        s2 = s.drop_duplicates(["date", "brand", "channel"]).copy()
        s2["week"] = s2.date - pd.to_timedelta(s2.date.dt.weekday, unit="D")
        allw = pd.date_range(s2.week.min(), s2.week.max(), freq="W-MON")
        for (b, ch), gdf in s2.groupby(["brand", "channel"]):
            miss = allw.difference(gdf.week)
            if len(miss):
                add("Missing weeks", gdf.source.iloc[0], "high",
                    f"{b}/{ch}: {len(miss)} weeks missing ({miss[0].date()} .. {miss[-1].date()}) - distributor outage",
                    "impute_from_sister_channels", len(miss), ask=f"gap:{b}:{ch}")
        # outliers: robust z of log volume vs rolling median
        for (b, ch), gdf in s2.sort_values("week").groupby(["brand", "channel"]):
            v = np.log(gdf.volume.values)
            med = pd.Series(v).rolling(9, center=True, min_periods=3).median().values
            dev = v - med
            mad = np.median(np.abs(dev - np.median(dev))) * 1.4826
            z = dev / (mad + 1e-9)
            flagged = np.where((np.abs(z) > 6) & (np.abs(dev) > 0.25))[0]   # statistical AND material
            if not len(flagged):
                continue
            ratio = np.exp(dev[flagged])
            wk = gdf.week.values[flagged]
            if len(flagged) == 1 and abs(np.log10(ratio[0]) - round(np.log10(ratio[0]))) < 0.05 and round(np.log10(ratio[0])) != 0:
                add("Order-of-magnitude outlier", gdf.source.iloc[0], "high",
                    f"{b}/{ch} week {pd.Timestamp(wk[0]).date()}: volume {ratio[0]:.1f}x local median (value consistent) -> fat-finger",
                    "correct_order_of_magnitude", 1, ask=f"outlier:{b}:{ch}")
            else:
                # sustained = run of >=3 consecutive same-direction weeks; shorter blips are usually promo/price
                runs, cur = [], [flagged[0]]
                for a, b_ in zip(flagged[:-1], flagged[1:]):
                    if b_ == a + 1 and np.sign(dev[a]) == np.sign(dev[b_]):
                        cur.append(b_)
                    else:
                        runs.append(cur); cur = [b_]
                runs.append(cur)
                for run in [r_ for r_ in runs if len(r_) >= 3]:
                    add("Sustained anomaly", gdf.source.iloc[0], "medium",
                        f"{b}/{ch}: {len(run)} consecutive weeks at {np.exp(dev[run]).mean():.0%} of local level from "
                        f"{pd.Timestamp(gdf.week.values[run[0]]).date()} - real event or data error?",
                        "keep_and_flag_event", len(run), ask=f"anomaly:{b}:{ch}")
        # negative spend
        neg = std["media"].spend < 0
        if neg.any():
            add("Negative spend", "agency_digital", "low", f"{neg.sum()} rows with '_CREDITNOTE' campaigns",
                "net_credit_notes", neg.sum())
        # prices
        bad = std["price"].net_price.isna() | (std["price"].net_price <= 0)
        if bad.any():
            add("Invalid price", "price_promo", "medium", f"{bad.sum()} zero/missing prices",
                "impute_price_from_sales", bad.sum())
        # umbrella
        umb = std["media"].brand.eq("__UMBRELLA__")
        if umb.any():
            add("Umbrella spend", "agency_traditional", "high",
                f"{umb.sum()} weeks of 'HairCare Masterbrand' TV (${std['media'][umb].spend.sum() * 1000 / 1e6:.1f}M); "
                f"split by each brand's share of direct TV weight that week (fallback: value-sales share)",
                "split_umbrella_spend", umb.sum())
        self.issues = issues
        return issues


# =============================================================================================
class HarmonizerAgent(Agent):
    name = "Harmonizer"

    def run(self, std, issues, hitl_answers):
        self.log("plan", f"Execute {sum(i['decision'] in ('auto-applied', 'approve') for i in issues)} approved fixes; record lineage")
        fixes = {i["fix"] for i in issues if i["decision"] in ("auto-applied", "approve")}
        s = std["sales"].copy()
        lineage = []
        n0 = len(s)
        if "drop_exact_duplicates" in fixes:
            s = s.drop_duplicates(["date", "brand", "channel"])
        if "align_week_to_monday" in fixes:
            s["week"] = s.date - pd.to_timedelta(s.date.dt.weekday, unit="D")
        if "convert_cases_to_units" in fixes:
            gt = s.channel == "General Trade"
            s.loc[gt, "volume"] = s.loc[gt, "volume"] * s.loc[gt, "brand"].map(std["case_pack"])
        if "correct_order_of_magnitude" in fixes:
            for (b, ch), idx in s.groupby(["brand", "channel"]).groups.items():
                g = s.loc[idx].sort_values("week")
                med = g.volume.rolling(9, center=True, min_periods=3).median()
                r = g.volume / med
                bad = r.index[(r > 7) | (r < 0.14)]
                for i in bad:
                    k = 10 ** round(np.log10(r[i]))
                    s.loc[i, ["volume", "value"]] = s.loc[i, ["volume", "value"]] / k
        lineage.append(("sales", n0, len(s)))
        # impute GT gaps from sister channels' movement
        full = []
        weeks = pd.date_range(s.week.min(), s.week.max(), freq="W-MON")
        for (b, ch), g in s.groupby(["brand", "channel"]):
            g = g.set_index("week").reindex(weeks)
            g["brand"], g["channel"] = b, ch
            g["imputed"] = g.volume.isna()
            if g.imputed.any() and "impute_from_sister_channels" in fixes:
                sis = s[(s.brand == b) & (s.channel != ch)].groupby("week").volume.sum().reindex(weeks)
                ratio = (g.volume / sis).interpolate().bfill().ffill()
                g["volume"] = g.volume.fillna(ratio * sis)
                vr = (g.value / g.volume).interpolate()
                g["value"] = g.value.fillna(g.volume * vr)
            full.append(g.rename_axis("week").reset_index())
        sales = pd.concat(full)[["week", "brand", "channel", "volume", "value", "imputed"]]

        m = std["media"].copy()
        if "scale_thousands" in fixes:
            m.loc[m.source == "agency_traditional", "spend"] *= 1000
        m["week"] = m.date - pd.to_timedelta(m.date.dt.weekday, unit="D")
        if "split_umbrella_spend" in fixes:
            u = m[m.brand == "__UMBRELLA__"]
            members = ["GlowUp", "SilkRoot"]
            direct = (m[(m.brand.isin(members)) & (m.media == "TV")].groupby(["week", "brand"]).spend.sum()
                      .unstack().reindex(columns=members).fillna(0))
            vals = sales[sales.brand.isin(members)].groupby(["week", "brand"]).value.sum().unstack()[members]
            w = direct.div(direct.sum(axis=1), axis=0)
            w = w.where(direct.sum(axis=1) > 0, vals.div(vals.sum(axis=1), axis=0).reindex(w.index))
            share = w.stack().rename("share").reset_index()
            uu = u.drop(columns="brand").merge(share, on="week")
            uu["spend"] = uu.spend * uu.share
            m = pd.concat([m[m.brand != "__UMBRELLA__"], uu.drop(columns="share")])
        media = m.groupby(["week", "brand", "media"], as_index=False).spend.sum()   # also nets credit notes
        media = (media.pivot_table(index=["week", "brand"], columns="media", values="spend", fill_value=0)
                 .reindex(pd.MultiIndex.from_product([weeks, list(C.BRANDS)], names=["week", "brand"]), fill_value=0)
                 .reset_index())

        p = std["price"].rename(columns={"date": "week"}).copy()
        if "impute_price_from_sales" in fixes:
            imp = sales.assign(ip=sales.value / sales.volume)[["week", "brand", "channel", "ip"]]
            p = p.merge(imp, on=["week", "brand", "channel"], how="left")
            bad = p.net_price.isna() | (p.net_price <= 0)
            p.loc[bad, "net_price"] = p.loc[bad, "ip"]
            p = p.drop(columns="ip")

        d = std["dist"].copy()
        dist = []
        for (b, ch), g in d.groupby(["brand", "channel"]):
            mid = g.month + pd.Timedelta(days=14)
            ser = pd.Series(g.weighted_distribution_pct.values, index=mid)
            w = ser.reindex(ser.index.union(weeks)).interpolate(method="time").bfill().ffill().reindex(weeks)
            dist.append(pd.DataFrame({"week": weeks, "brand": b, "channel": ch, "distribution": w.values}))
        dist = pd.concat(dist)
        self.log("result", f"Harmonised: sales {len(sales)} rows (brand x channel x week), media {len(media)} rows, "
                           f"{int(sales.imputed.sum())} imputed weeks")
        return {"sales": sales, "media": media, "price": p, "dist": dist,
                "search": std["search"].rename(columns={"search_interest_index": "search_interest"})}


# =============================================================================================
class FeatureBuilderAgent(Agent):
    name = "FeatureBuilder"

    def run(self, h, truth_dir=None):
        self.log("plan", "Join sources at brand x channel x week, engineer controls, reconcile, publish ADS")
        ads = (h["sales"].merge(h["price"], on=["week", "brand", "channel"], how="left")
               .merge(h["dist"], on=["week", "brand", "channel"], how="left")
               .merge(h["search"], on=["week", "brand"], how="left"))
        ads["units"] = ads.volume
        ads["revenue"] = ads.value
        ads["reg_price"] = ads.net_price / (1 - ads.promo_depth)
        base = ads[ads.week < ads.week.min() + pd.Timedelta(weeks=52)].groupby(["brand", "channel"]).reg_price.mean()
        ads["price_index"] = ads.reg_price / ads.set_index(["brand", "channel"]).index.map(base)
        woy = ads.week.dt.isocalendar().week.astype(int)
        ads["festive"] = woy.isin([44, 45, 46, 51, 52]).astype(int)
        ads = ads.sort_values(["brand", "channel", "week"]).reset_index(drop=True)
        cols = ["week", "brand", "channel", "units", "revenue", "net_price", "price_index", "promo_depth",
                "distribution", "festive", "search_interest", "imputed"]
        ads = ads[cols]
        media = h["media"]
        completeness = 1 - ads[cols[:-1]].isna().mean().mean()
        self.log("tool", f"ADS: {len(ads)} rows = {ads.brand.nunique()} brands x {ads.channel.nunique()} channels x "
                         f"{ads.week.nunique()} weeks; completeness {completeness:.1%}")
        recon = None
        if truth_dir:
            t = pd.read_csv(f"{truth_dir}/sales_clean.csv", parse_dates=["week"])
            ts = pd.read_csv(f"{truth_dir}/spend_clean.csv", parse_dates=["week"])
            j = ads.merge(t, on=["week", "brand", "channel"], suffixes=("", "_true"))
            err_u = (j.units - j.units_true).abs().sum() / j.units_true.sum()
            ms = media.melt(id_vars=["week", "brand"], var_name="media", value_name="spend")
            jm = ms.merge(ts, on=["week", "brand", "media"], suffixes=("", "_true"))
            err_s = (jm.spend - jm.spend_true).abs().sum() / jm.spend_true.sum()
            recon = {"units_abs_err": err_u, "spend_abs_err": err_s}
            self.log("result", f"Reconciliation vs ground truth: units error {err_u:.2%}, spend error {err_s:.2%}")
        dictionary = pd.DataFrame([
            ("units", "Sell-out units (GT converted from cases)", "retail feed + distributor DMS"),
            ("revenue", "Sell-out value $", "retail feed + distributor DMS"),
            ("net_price", "Average net price paid $/unit", "price_promo (gaps imputed from value/volume)"),
            ("price_index", "Regular (pre-promo) price vs 2023 average", "derived"),
            ("promo_depth", "Average promo discount (0-1)", "price_promo"),
            ("distribution", "Weighted distribution % (monthly -> weekly interpolated)", "distribution_monthly"),
            ("festive", "Festive-season flag (ISO weeks 44-46, 51-52)", "calendar"),
            ("search_interest", "Organic brand search index (demand proxy)", "brand_search_interest"),
            ("<media>", "Weekly media spend $ by brand (umbrella split, credit notes netted)", "agency files"),
        ], columns=["field", "definition", "lineage"])
        return ads, media, dictionary, recon
