"""
Canonical taxonomy, ground-truth parameters for the synthetic universe,
and the media benchmark library used as Bayesian priors.

Everything here is fictional. "Northstar Consumer Co." is a made-up company.
"""

COMPANY = "Northstar Consumer Co."

# ----- Hierarchy: Company > Category > Brand > Sales channel -----------------
BRANDS = {
    "GlowUp":     {"category": "Hair Care", "price": 6.50, "margin": 0.55},
    "SilkRoot":   {"category": "Hair Care", "price": 8.20, "margin": 0.58},
    "CrunchBite": {"category": "Snacks",    "price": 2.40, "margin": 0.42},
    "PureSip":    {"category": "Beverages", "price": 3.10, "margin": 0.45},
}

SALES_CHANNELS = ["Modern Trade", "General Trade", "E-Commerce"]

# channel price multiplier vs brand list price (GT cheaper, ECOM slightly cheaper)
CHANNEL_PRICE_MULT = {"Modern Trade": 1.00, "General Trade": 0.92, "E-Commerce": 0.95}

MEDIA = ["TV", "Digital Video", "Social", "Paid Search", "Retail Media", "OOH"]

# Base weekly units by brand x channel
BASE_UNITS = {
    "GlowUp":     {"Modern Trade": 105000, "General Trade": 152000, "E-Commerce": 43000},
    "SilkRoot":   {"Modern Trade": 58000, "General Trade": 48000, "E-Commerce": 35000},
    "CrunchBite": {"Modern Trade": 300000, "General Trade": 525000, "E-Commerce": 65000},
    "PureSip":    {"Modern Trade": 220000, "General Trade": 238000, "E-Commerce": 53000},
}

# Annual media budget per brand ($) and the media mix share
ANNUAL_BUDGET = {"GlowUp": 22e6, "SilkRoot": 11e6, "CrunchBite": 26e6, "PureSip": 18e6}
MIX = {
    "GlowUp":     {"TV": .38, "Digital Video": .18, "Social": .16, "Paid Search": .08, "Retail Media": .12, "OOH": .08},
    "SilkRoot":   {"TV": .20, "Digital Video": .22, "Social": .26, "Paid Search": .10, "Retail Media": .17, "OOH": .05},
    "CrunchBite": {"TV": .46, "Digital Video": .16, "Social": .12, "Paid Search": .05, "Retail Media": .08, "OOH": .13},
    "PureSip":    {"TV": .40, "Digital Video": .17, "Social": .14, "Paid Search": .06, "Retail Media": .10, "OOH": .13},
}

# ----- GROUND TRUTH (hidden from the model; used only to score recovery) ------
TRUE_DECAY = {"TV": 0.65, "Digital Video": 0.40, "Social": 0.25, "Paid Search": 0.10, "Retail Media": 0.15, "OOH": 0.50}
# half-saturation point expressed as a multiple of mean weekly adstocked spend
TRUE_HALFSAT = {"TV": 1.1, "Digital Video": 0.9, "Social": 0.8, "Paid Search": 0.7, "Retail Media": 0.8, "OOH": 1.3}
TRUE_HILL_SLOPE = 1.0  # fixed (concave) curve

# True revenue ROI (incremental revenue / spend) by brand x media
TRUE_ROI = {
    "GlowUp":     {"TV": 1.15, "Digital Video": 1.45, "Social": 1.20, "Paid Search": 2.40, "Retail Media": 2.10, "OOH": 0.55},
    "SilkRoot":   {"TV": 0.85, "Digital Video": 1.60, "Social": 1.75, "Paid Search": 2.80, "Retail Media": 2.60, "OOH": 0.45},
    "CrunchBite": {"TV": 1.40, "Digital Video": 1.10, "Social": 0.90, "Paid Search": 1.60, "Retail Media": 1.80, "OOH": 0.75},
    "PureSip":    {"TV": 1.25, "Digital Video": 1.20, "Social": 1.05, "Paid Search": 1.90, "Retail Media": 1.70, "OOH": 0.65},
}
# How each media's effect splits across sales channels (shares of incremental units)
MEDIA_CHANNEL_SPLIT = {
    "TV":            {"Modern Trade": 0.40, "General Trade": 0.48, "E-Commerce": 0.12},
    "Digital Video": {"Modern Trade": 0.38, "General Trade": 0.32, "E-Commerce": 0.30},
    "Social":        {"Modern Trade": 0.35, "General Trade": 0.25, "E-Commerce": 0.40},
    "Paid Search":   {"Modern Trade": 0.20, "General Trade": 0.10, "E-Commerce": 0.70},
    "Retail Media":  {"Modern Trade": 0.00, "General Trade": 0.00, "E-Commerce": 1.00},
    "OOH":           {"Modern Trade": 0.45, "General Trade": 0.45, "E-Commerce": 0.10},
}

# ----- BENCHMARK LIBRARY (priors). Expressed in ROI space -> business friendly --
# mean / sd of revenue ROI; decay range; half-saturation range
BENCHMARKS = {
    "TV":            {"roi_mean": 1.1, "roi_sd": 0.5, "decay": (0.40, 0.85), "halfsat": (0.6, 2.0)},
    "Digital Video": {"roi_mean": 1.3, "roi_sd": 0.6, "decay": (0.20, 0.65), "halfsat": (0.5, 1.8)},
    "Social":        {"roi_mean": 1.2, "roi_sd": 0.6, "decay": (0.05, 0.50), "halfsat": (0.4, 1.6)},
    "Paid Search":   {"roi_mean": 2.0, "roi_sd": 1.2, "decay": (0.00, 0.30), "halfsat": (0.3, 1.5)},
    "Retail Media":  {"roi_mean": 2.0, "roi_sd": 0.9, "decay": (0.00, 0.40), "halfsat": (0.4, 1.6)},
    "OOH":           {"roi_mean": 0.7, "roi_sd": 0.4, "decay": (0.30, 0.80), "halfsat": (0.6, 2.2)},
}
# Plausibility guardrails used by the Validator agent (ROI outside -> red flag)
ROI_GUARDRAILS = {"TV": (0.3, 2.5), "Digital Video": (0.3, 3.0), "Social": (0.2, 3.0),
                  "Paid Search": (0.5, 3.5), "Retail Media": (0.5, 4.0), "OOH": (0.1, 1.8)}

START_DATE = "2023-01-02"   # Monday
N_WEEKS = 156               # 3 years
SEED = 7
