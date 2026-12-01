# Agentic MMX demo - run report

Final model version: **v3**

## Data quality issues detected and resolved

| ID | Check | Source | Evidence | Fix | Decision |
|---|---|---|---|---|---|
| DQ01 | Duplicate rows | distributor_GT | 9 exact duplicate brand-channel-weeks (re-sent file) | drop_exact_duplicates | auto-applied |
| DQ02 | Inconsistent week definition | all sales | week anchors differ: {'E-Commerce': 'Sunday', 'General Trade': 'Monday', 'Modern Trade': 'Saturday'} | align_week_to_monday | auto-applied |
| DQ03 | Daily grain | agency_digital | digital spend is daily; model grain is ISO week | aggregate_daily_to_weekly | auto-applied |
| DQ04 | Monthly grain | distribution | weighted distribution is monthly | interpolate_monthly_to_weekly | auto-applied |
| DQ05 | Unit-of-measure mismatch | distributor_GT | CrunchBite: GT implied price/unit is 22.5x MT/ECOM; case pack master = 24 -> volume is in CASES | convert_cases_to_units | auto-applied |
| DQ06 | Unit-of-measure mismatch | distributor_GT | GlowUp: GT implied price/unit is 11.2x MT/ECOM; case pack master = 12 -> volume is in CASES | convert_cases_to_units | auto-applied |
| DQ07 | Unit-of-measure mismatch | distributor_GT | PureSip: GT implied price/unit is 11.5x MT/ECOM; case pack master = 12 -> volume is in CASES | convert_cases_to_units | auto-applied |
| DQ08 | Unit-of-measure mismatch | distributor_GT | SilkRoot: GT implied price/unit is 11.5x MT/ECOM; case pack master = 12 -> volume is in CASES | convert_cases_to_units | auto-applied |
| DQ09 | Scale mismatch | agency_traditional | median weekly TV/OOH spend 24 vs digital 173,049; column header 'Spend_000' | scale_thousands | auto-applied |
| DQ10 | Missing weeks | distributor_GT | CrunchBite/General Trade: 3 weeks missing (2024-02-26 .. 2024-03-11) - distributor outage | impute_from_sister_channels | approve |
| DQ11 | Order-of-magnitude outlier | retail_feed | GlowUp/Modern Trade week 2024-05-06: volume 10.3x local median (value consistent) -> fat-finger | correct_order_of_magnitude | approve |
| DQ12 | Sustained anomaly | retail_feed | SilkRoot/E-Commerce: 4 consecutive weeks at 45% of local level from 2025-05-05 - real event or data error? | keep_and_flag_event | keep data unchanged; flag for brand team |
| DQ13 | Negative spend | agency_digital | 6 rows with '_CREDITNOTE' campaigns | net_credit_notes | auto-applied |
| DQ14 | Invalid price | price_promo | 5 zero/missing prices | impute_price_from_sales | auto-applied |
| DQ15 | Umbrella spend | agency_traditional | 156 weeks of 'HairCare Masterbrand' TV ($11.1M); split by each brand's share of direct TV weight that week (fallback: value-sales share) | split_umbrella_spend | auto-applied |

## Model version history

| Version | ROI median abs % error | ROIs within 20% | Search ROI (truth) | Median R2 | Median OOS MAPE |
|---|---|---|---|---|---|
| v1 | 14.4% | 58% | 13.88 (2.18) | 0.949 | 2.8% |
| v2 | 14.1% | 58% | 5.05 (2.18) | 0.960 | 2.2% |
| v3 | 12.7% | 67% | 2.66 (2.18) | 0.959 | 2.2% |

## Changelog

- v1 (ModelSpec): Initial benchmark specification
- v2 (Validator+BrandTeam): {'op': 'add_control', 'variable': 'search_interest'}
- v2 (Validator+BrandTeam): {'op': 'add_event_dummy', 'brand': 'SilkRoot', 'channel': 'E-Commerce', 'start': '2025-05-05', 'end': '2025-05-26', 'label': 'stock-out'}
- v2 (Validator+BrandTeam): {'op': 'set_prior', 'brand': 'CrunchBite', 'media': 'Digital Video', 'roi_mean': 1.05, 'roi_sd': 0.122, 'source': 'geo-lift experiment'}
- v3 (Validator+BrandTeam): {'brand': 'GlowUp', 'media': 'Paid Search', 'op': 'set_prior', 'roi_mean': 2.0, 'roi_sd': 0.5, 'source': 'validator: benchmark, un-pooled'}
- v3 (Validator+BrandTeam): {'brand': 'SilkRoot', 'media': 'Paid Search', 'op': 'set_prior', 'roi_mean': 2.0, 'roi_sd': 0.5, 'source': 'validator: benchmark, un-pooled'}
- v3 (Validator+BrandTeam): {'brand': 'CrunchBite', 'media': 'Paid Search', 'op': 'set_prior', 'roi_mean': 2.0, 'roi_sd': 0.5, 'source': 'validator: benchmark, un-pooled'}
- v3 (Validator+BrandTeam): {'brand': 'PureSip', 'media': 'Paid Search', 'op': 'set_prior', 'roi_mean': 2.0, 'roi_sd': 0.5, 'source': 'validator: benchmark, un-pooled'}

## Optimisation scenarios

| Scenario | Spend $M | Inc. revenue $M | Change |
|---|---|---|---|
| S1 Within-brand reallocation (budget-neutral) | 75.4 -> 75.4 | 106.0 -> 109.1 | +2.9% |
| S2 Portfolio reallocation (brand budgets +/-25%) | 75.4 -> 75.4 | 106.0 -> 109.2 | +3.0% |
| S3 Budget cut -15% (minimise revenue loss) | 75.4 -> 64.1 | 106.0 -> 100.9 | -4.8% |
| S4 Same revenue, minimum spend | 75.4 -> 70.8 | 106.0 -> 106.0 | -0.0% |
| S5 Portfolio reallocation, profit objective | 75.4 -> 75.4 | 106.0 -> 108.8 | +2.6% |

## Insight agent Q&A

**Q: Which media gives SilkRoot the best return, and where are we over-spending?**  
_tool: roi_table_  
SilkRoot: best ROI is Paid Search at $2.57 revenue per $1 (80% range 2.30-2.85). Weakest marginal return is TV: the next $1 returns $0.25 vs $0.55 on average, i.e. it is past its efficient point - first place to trim.

**Q: Why did PureSip E-Commerce revenue change in Q2 2025 vs Q2 2024?**  
_tool: explain_change_  
PureSip E-Commerce revenue moved +1.2% (2024Q2 $4.87M -> 2025Q2 $4.93M). Top drivers: Base (trend+seasonality) +0.31M; Organic demand -0.19M; TV -0.08M. Unexplained residual +0.00M.

**Q: What happens if we cut CrunchBite TV by 20% and move it to Digital Video?**  
_tool: what_if_  
CrunchBite: TV -20% with freed budget moved to Digital Video changes next-year incremental revenue by -$0.97M (-0.9% of portfolio media revenue) at the same spend. Marginal ROI of Digital Video is 0.43 vs 0.70 for TV, so the move destroys value - recommend against it.

**Q: If my total budget is cut by 10%, where should I take the money from?**  
_tool: optimize_  
With a -10% budget, the optimiser takes money from OOH ($4.3M), TV ($3.2M), Social ($2.4M) and protects Paid Search, Retail Media. Incremental revenue falls 2.1%, versus about 10% for a pro-rata cut.

**Q: How much of GlowUp's 2025 revenue is driven by media vs base?**  
_tool: decomposition_  
GlowUp 2025: media drives 23.2% of revenue ($31.6M); largest media driver is TV (6.7%). Base demand is 80.0%; promotions add 3.7%.

**Q: How confident are we in the Paid Search ROI for GlowUp?**  
_tool: confidence_  
GlowUp Paid Search: ROI 2.98 (80% range 2.75-3.21); prior 2.00 from 'validator: benchmark, un-pooled'. Version history: v1 10.46 -> v2 5.20 -> v3 2.98. Moderate confidence: estimate depends on the demand-proxy control; validator recommends a geo hold-out test before scaling spend beyond +20% (optimiser already caps it).


## Business pushback handled by sensitivity test

Requested SilkRoot TV ROI = 1.5. Current 0.55; forcing the prior gives 1.35, fit error +3.4%, OOS MAPE 2.3% -> 2.2%. Verdict: data does not support it.