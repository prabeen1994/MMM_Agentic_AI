"""
Synthetic multi-brand CPG universe.

Produces two things:
  1. data/truth/   -> the clean ground truth (true contributions, true ROI).  The model NEVER sees this;
                      it is only used to score how well the pipeline recovers reality.
  2. data/raw/     -> what a real MMX team actually receives: 7 files from 5 "vendors", each with
                      realistic defects that agents must detect and fix.

Injected data challenges (all realistic, all seen in real CPG engagements):
  D1  Brand names inconsistent across sources ("GLOW UP", "Glowup 200ml", campaign codes "GLWUP")
  D2  Sales-channel codes inconsistent ("MT", "Mod Trade", "ECOM", "E-Com")
  D3  Week definitions differ (retail feed = week ending Saturday, e-com = week ending Sunday, GT = Monday start)
  D4  General Trade distributor reports CASES not units (case pack differs by brand)
  D5  Missing weeks: GT distributor outage for CrunchBite (3 weeks)
  D6  Duplicate rows from a re-sent distributor file
  D7  Fat-finger outlier (x10) in one Modern Trade week
  D8  Traditional agency reports spend in $'000; digital agency in $ and at DAILY grain
  D9  Platform names need mapping to media taxonomy (Facebook/Instagram -> Social, Hotstar/YouTube -> Digital Video ...)
  D10 Negative spend rows (agency credit notes)
  D11 Umbrella "HairCare Masterbrand" TV spend that must be split across GlowUp & SilkRoot
  D12 Distribution only available MONTHLY -> needs weekly interpolation
  D13 Zero / missing prices in the price file
  Hidden modelling traps (not data errors, but things the modelling agents must catch):
  M1  Paid Search spend reacts to an unobserved demand shock -> naive model over-credits Search
  M2  CrunchBite TV and Digital Video are always flighted together -> collinearity
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from . import config as C
from .transforms import media_feature, geometric_adstock

CASE_PACK = {"GlowUp": 12, "SilkRoot": 12, "CrunchBite": 24, "PureSip": 12}
CAMPAIGN_CODE = {"GlowUp": "GLWUP", "SilkRoot": "SLKRT", "CrunchBite": "CRNCH", "PureSip": "PSIP"}
FESTIVE_WEEKS = {44, 45, 46, 51, 52}


def _season(brand, woy):
    cat = C.BRANDS[brand]["category"]
    if cat == "Beverages":    # summer peak
        return 0.28 * np.exp(-((woy - 22) / 6.0) ** 2) - 0.05
    if cat == "Snacks":       # festive peaks
        return 0.22 * np.isin(woy, list(FESTIVE_WEEKS)) + 0.05 * np.sin(2 * np.pi * woy / 52)
    return 0.06 * np.sin(2 * np.pi * (woy - 10) / 52) + 0.08 * np.isin(woy, list(FESTIVE_WEEKS))


def _flighting(rng, n, on_prob=0.35, min_len=3, max_len=7):
    """On/off bursts typical of TV/OOH."""
    on = np.zeros(n)
    t = 0
    while t < n:
        if rng.random() < on_prob:
            L = rng.integers(min_len, max_len + 1)
            on[t:t + L] = rng.uniform(0.7, 1.3)
            t += L + rng.integers(2, 5)
        else:
            t += 1
    return on


def generate(out_dir: str = "data") -> dict:
    rng = np.random.default_rng(C.SEED)
    weeks = pd.date_range(C.START_DATE, periods=C.N_WEEKS, freq="W-MON")
    woy = weeks.isocalendar().week.values.astype(int)
    n = len(weeks)
    t_idx = np.arange(n)

    # ---- unobserved demand shocks (trap M1) --------------------------------
    shocks = {}
    for b in C.BRANDS:
        s = np.zeros(n)
        for t in range(1, n):
            s[t] = 0.75 * s[t - 1] + (rng.normal(0, 0.06) if rng.random() < 0.25 else 0)
        shocks[b] = s

    # ---- media spend --------------------------------------------------------
    spend_rows = []
    spend = {}
    for b in C.BRANDS:
        weekly_budget = C.ANNUAL_BUDGET[b] / 52
        season_shape = 1 + _season(b, woy)
        tv_flight = _flighting(rng, n)
        for m in C.MEDIA:
            share = C.MIX[b][m]
            if m == "TV":
                pat = tv_flight
            elif m == "Digital Video":
                pat = tv_flight.copy() if b == "CrunchBite" else (0.5 * tv_flight + 0.5 * _flighting(rng, n, 0.45))
                if b == "CrunchBite":
                    pat = pat * rng.uniform(0.9, 1.1, n)          # trap M2: near-perfect collinearity
            elif m == "Social":
                pat = 1 + 0.35 * rng.standard_normal(n)
            elif m == "Paid Search":
                pat = season_shape * (1 + 6.0 * shocks[b]) * (1 + 0.15 * rng.standard_normal(n))  # trap M1
            elif m == "Retail Media":
                pat = (1 + 0.6 * np.isin(woy, list(FESTIVE_WEEKS))) * (1 + 0.25 * rng.standard_normal(n))
            else:  # OOH
                pat = _flighting(rng, n, 0.2, 4, 8)
            pat = np.clip(pat, 0, None)
            x = pat / pat.mean() * weekly_budget * share
            spend[(b, m)] = x
            for i, w in enumerate(weeks):
                spend_rows.append((w, b, m, x[i]))
    spend_df = pd.DataFrame(spend_rows, columns=["week", "brand", "media", "spend"])

    # ---- sales, price, promo, distribution ----------------------------------
    sales_rows, contrib_rows = [], []
    for b, binfo in C.BRANDS.items():
        # media features with TRUE parameters
        feats = {m: media_feature(spend[(b, m)], C.TRUE_DECAY[m], C.TRUE_HALFSAT[m]) for m in C.MEDIA}
        for ch in C.SALES_CHANNELS:
            base = C.BASE_UNITS[b][ch]
            trend = (0.0007 if ch != "E-Commerce" else 0.0028) * t_idx
            season = _season(b, woy)
            reg_price = binfo["price"] * C.CHANNEL_PRICE_MULT[ch] * np.where(weeks >= "2024-04-01", 1.06, 1.0)
            reg_price = reg_price * (1 + 0.01 * rng.standard_normal(n))
            promo = np.where(rng.random(n) < 0.18, rng.choice([0.10, 0.15, 0.20, 0.25], n), 0.0)
            net_price = reg_price * (1 - promo)
            price_idx = reg_price / reg_price[:52].mean()
            dist = np.clip(72 + 4 * np.sin(t_idx / 20) + rng.normal(0, 0.6, n), 40, 99)
            if b == "SilkRoot" and ch == "E-Commerce":
                dist = dist + np.where(weeks >= "2024-06-03", 12, 0)   # new listing step-change

            c_base = base * (1 + season + trend)
            c_price = base * (-1.6) * (price_idx - 1)
            c_promo = base * 1.9 * promo
            c_dist = base * 0.012 * (dist - 72)
            c_shock = base * 1.0 * shocks[b]                    # unobserved driver
            c_media = {}
            avg_price = net_price.mean()
            for m in C.MEDIA:
                split = C.MEDIA_CHANNEL_SPLIT[m][ch]
                target_rev = C.TRUE_ROI[b][m] * spend[(b, m)].sum() * split
                beta = target_rev / avg_price / feats[m].sum() if split > 0 else 0.0
                c_media[m] = beta * feats[m]
            noise = rng.normal(0, 0.035 * base, n)
            units = c_base + c_price + c_promo + c_dist + c_shock + sum(c_media.values()) + noise
            c_event = np.zeros(n)
            if b == "SilkRoot" and ch == "E-Commerce":          # real event: Amazon stock-out, 4 weeks
                oos = (weeks >= "2025-05-05") & (weeks <= "2025-05-26")
                c_event = np.where(oos, -0.55 * units, 0.0)
                units = units + c_event
            for i, w in enumerate(weeks):
                sales_rows.append((w, b, ch, units[i], net_price[i], promo[i], dist[i]))
                row = {"week": w, "brand": b, "channel": ch, "base": c_base[i], "price": c_price[i],
                       "promo": c_promo[i], "distribution": c_dist[i], "unobserved_shock": c_shock[i],
                       "noise": noise[i], "event": c_event[i], "net_price": net_price[i]}
                row.update({f"media_{m}": c_media[m][i] for m in C.MEDIA})
                contrib_rows.append(row)
    truth_sales = pd.DataFrame(sales_rows, columns=["week", "brand", "channel", "units", "net_price",
                                                    "promo_depth", "distribution"])
    truth_contrib = pd.DataFrame(contrib_rows)

    # realised true ROI (for scoring)
    roi_rows = []
    for b in C.BRANDS:
        tb = truth_contrib[truth_contrib.brand == b]
        for m in C.MEDIA:
            rev = (tb[f"media_{m}"] * tb["net_price"]).sum()
            sp = spend[(b, m)].sum()
            roi_rows.append((b, m, rev / sp))
    true_roi = pd.DataFrame(roi_rows, columns=["brand", "media", "true_roi"])

    _write_truth(out_dir, truth_sales, truth_contrib, true_roi, spend_df)
    _write_raw(out_dir, rng, truth_sales, spend_df, weeks)
    # 7. Google-Trends-style brand search interest (organic demand proxy; available but NOT used in v1 spec)
    gt_rows = []
    for b in C.BRANDS:
        idx = 50 * (1 + 4.0 * shocks[b]) * (1 + 0.04 * rng.standard_normal(n))
        gt_rows += [(w.strftime("%Y-%m-%d"), b, round(v, 1)) for w, v in zip(weeks, idx)]
    pd.DataFrame(gt_rows, columns=["week", "brand", "search_interest_index"]).to_csv(
        os.path.join(out_dir, "raw", "brand_search_interest.csv"), index=False)
    return {"weeks": weeks, "true_roi": true_roi}


def _write_truth(out_dir, sales, contrib, roi, spend):
    d = os.path.join(out_dir, "truth")
    os.makedirs(d, exist_ok=True)
    sales.to_csv(f"{d}/sales_clean.csv", index=False)
    contrib.to_csv(f"{d}/true_contributions.csv", index=False)
    roi.to_csv(f"{d}/true_roi.csv", index=False)
    spend.to_csv(f"{d}/spend_clean.csv", index=False)


def _write_raw(out_dir, rng, sales, spend, weeks):
    d = os.path.join(out_dir, "raw")
    os.makedirs(d, exist_ok=True)

    brand_variants = {"GlowUp": ["GlowUp", "GLOW UP", "Glowup 200ml"], "SilkRoot": ["SilkRoot", "SILK ROOT", "Silk-Root"],
                      "CrunchBite": ["CrunchBite", "CRUNCH BITE", "Crunchbite Masala"], "PureSip": ["PureSip", "PURE SIP", "Puresip Mango"]}
    ch_codes = {"Modern Trade": ["MT", "Mod Trade"], "E-Commerce": ["ECOM", "E-Com"]}

    # --- 1. Retailer/syndicated feed: MT (week ending SAT) + ECOM (week ending SUN) ---------------
    rf = sales[sales.channel.isin(["Modern Trade", "E-Commerce"])].copy()
    rf["Wk_Ending"] = np.where(rf.channel == "Modern Trade", rf.week + pd.Timedelta(days=5), rf.week + pd.Timedelta(days=6))
    rf["Brand_Desc"] = [rng.choice(brand_variants[b]) for b in rf.brand]                         # D1
    rf["Chnl"] = [rng.choice(ch_codes[c]) for c in rf.channel]                                   # D2
    rf["Vol_Units"] = rf.units.round(0)
    rf["Val_Sales"] = (rf.units * rf.net_price).round(2)
    # D7 fat-finger outlier
    idx = rf[(rf.brand == "GlowUp") & (rf.channel == "Modern Trade")].index[70]
    rf.loc[idx, "Vol_Units"] *= 10
    rf.loc[idx, "Val_Sales"] *= 10
    rf[["Wk_Ending", "Brand_Desc", "Chnl", "Vol_Units", "Val_Sales"]].to_csv(f"{d}/sales_retail_feed.csv", index=False)

    # --- 2. GT distributor DMS: cases, Monday start, outage + duplicates -------------------------
    gt = sales[sales.channel == "General Trade"].copy()
    gt["period_start"] = gt.week.dt.strftime("%d/%m/%Y")
    gt["brand"] = [b.upper() for b in gt.brand]
    upc = {k.upper(): v for k, v in CASE_PACK.items()}
    gt["cases_sold"] = (gt.units / gt.brand.map(upc)).round(1)                                # D4
    gt["gross_value"] = (gt.units * gt.net_price).round(2)
    outage = gt[(gt.brand == "CRUNCHBITE")].index[60:63]                                      # D5
    gt = gt.drop(outage)
    dup = gt.sample(9, random_state=1)                                                         # D6
    gt = pd.concat([gt, dup]).sort_values(["brand", "week"])
    gt[["period_start", "brand", "cases_sold", "gross_value"]].to_csv(f"{d}/sales_distributor_GT.csv", index=False)
    pd.DataFrame([(k, v) for k, v in CASE_PACK.items()], columns=["brand", "units_per_case"]).to_csv(
        f"{d}/master_case_pack.csv", index=False)

    # --- 3. Traditional agency (TV, OOH): $'000, weekly, umbrella hair-care campaign ---------------
    trad = spend[spend.media.isin(["TV", "OOH"])].copy()
    trad["Spend_000"] = (trad.spend / 1000).round(2)                                           # D8
    trad["Medium"] = trad.media.map({"TV": "Television", "OOH": "Outdoor"})
    trad["Brand"] = trad.brand
    trad["Week"] = trad.week.dt.strftime("%Y-%m-%d")
    # D11: 35% of hair-care TV bought as an umbrella masterbrand campaign
    hair = trad[(trad.media == "TV") & (trad.brand.isin(["GlowUp", "SilkRoot"]))]
    umb = hair.groupby("Week", as_index=False).Spend_000.sum()
    umb["Spend_000"] = (umb.Spend_000 * 0.35).round(2)
    trad.loc[hair.index, "Spend_000"] = (trad.loc[hair.index, "Spend_000"] * 0.65).round(2)
    umb["Brand"] = "HairCare Masterbrand"
    umb["Medium"] = "Television"
    trad = pd.concat([trad[["Week", "Brand", "Medium", "Spend_000"]], umb[["Week", "Brand", "Medium", "Spend_000"]]])
    trad["GRPs"] = np.where(trad.Medium == "Television", (trad.Spend_000 / 6.5).round(1), np.nan)
    trad.to_csv(f"{d}/media_agency_traditional.csv", index=False)

    # --- 4. Digital agency: DAILY, $, platform names, campaign codes, credit notes ----------------
    plat_map = {"Digital Video": ["YouTube", "Hotstar"], "Social": ["Facebook", "Instagram"],
                "Paid Search": ["Google Ads - Search"], "Retail Media": ["Amazon Ads", "Walmart Connect"]}
    rows = []
    dig = spend[spend.media.isin(plat_map)]
    for r in dig.itertuples():
        plats = plat_map[r.media]
        w = rng.dirichlet(np.ones(7) * 4)
        for day in range(7):
            p = plats[day % len(plats)]
            camp = f"{CAMPAIGN_CODE[r.brand]}_{r.week.year}Q{(r.week.month - 1) // 3 + 1}_{p.split()[0][:4].upper()}"
            rows.append((r.week + pd.Timedelta(days=day), p, camp, round(r.spend * w[day], 2)))
    dd = pd.DataFrame(rows, columns=["date", "platform", "campaign_name", "cost_usd"])
    credits = dd.sample(6, random_state=3).copy()                                               # D10
    credits["cost_usd"] = -credits.cost_usd * 0.3
    credits["campaign_name"] = credits.campaign_name + "_CREDITNOTE"
    dd = pd.concat([dd, credits]).sort_values("date")
    dd.to_csv(f"{d}/media_agency_digital_daily.csv", index=False)

    # --- 5. Price & promo -------------------------------------------------------------------------
    pp = sales[["week", "brand", "channel", "net_price", "promo_depth"]].copy()
    pp.columns = ["week_start", "brand", "channel", "avg_net_price", "promo_depth_pct"]
    pp["promo_depth_pct"] = (pp.promo_depth_pct * 100).round(0)
    pp["avg_net_price"] = pp.avg_net_price.round(3)
    bad = pp.sample(5, random_state=11).index                                                    # D13
    pp.loc[bad[:3], "avg_net_price"] = 0
    pp.loc[bad[3:], "avg_net_price"] = np.nan
    pp.to_csv(f"{d}/price_promo.csv", index=False)

    # --- 6. Distribution: MONTHLY ----------------------------------------------------------------
    dist = sales[["week", "brand", "channel", "distribution"]].copy()
    dist["month"] = dist.week.dt.to_period("M").astype(str)
    dist = dist.groupby(["month", "brand", "channel"], as_index=False).distribution.mean().round(1)   # D12
    dist.columns = ["month", "brand", "channel", "weighted_distribution_pct"]
    dist.to_csv(f"{d}/distribution_monthly.csv", index=False)


if __name__ == "__main__":
    generate()
