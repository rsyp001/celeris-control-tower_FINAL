# Celeris Demand Forecasting & Planning Control Tower

Cleans the ERP extract, separates errors from real events, forecasts **unconstrained** monthly demand per SKU x region for
2026-11 -> 2028-05 (19 months, P10/P50/P90), and serves a two-part dashboard (history + forecast, shared filters).

## Setup and run
```bash
pip install -r requirements.txt
python run_pipeline.py            # first run ~12 min on 1 CPU (backtest is cached per origin in data/exp; --rebuild-backtest recomputes)
streamlit run app/dashboard.py
pytest -q                         # after the pipeline
```
Put the 7 raw CSVs in `data/raw/` first. Outputs: `submission.csv` (58,219 rows, validated) and everything in `data/clean/`.

## Layout
| Path | Purpose |
|---|---|
| `src/clean.py` | profiling, cleaning, issue log, `data_quality_report.json` |
| `src/anomalies.py` | panel grid, unconstrained demand, outlier detection + classification, series profile, event effects |
| `src/macro_lags.py`, `src/model.py` | lead/lag analysis; feature matrix (direct multi-horizon) |
| `src/forecast.py`, `src/final.py` | rolling-origin backtest, baselines, quantiles; lifecycle/launch/event rules, submission |
| `src/experiments.py`, `src/tune.py`, `src/final_eval.py`, `src/stats_models.py` | model zoo, Optuna tuning, 3-origin evaluation, statsforecast models (model selection) |
| `app/dashboard.py` | Streamlit app (11 tabs), reads only `data/clean/*` |
| `EXPLAIN_IT.md`, `DECISIONS.md`, `RESUME.md` | plain-language walkthrough, judgment-call log, resume bullets and pitch |
| `docs/` | figures, `MODEL_VALIDATION.md` (extra validation: significance tests, held-out origin, hierarchy, intervals), `cleaning_audit.txt` (cleaning re-verified against raw files) |
| `SUBMISSION_FORM.md` | what to upload and the text to paste into the submission form |
| `data/params/` | tuned hyper-parameters and Optuna trial logs |

## Cleaning: 34 issue types, 39,766 corrected rows (248,248 -> 244,592 train rows)
* **Duplicates:** 2,946 exact + 736 repeated Record_IDs (latest `Load_Timestamp` wins).
* **Dates:** 9,821 non-standard formats; 246 Year/Month contradicted Date (rebuilt); **30 rows dated 2062** (typo for 2026, Date was after its own load time) recovered from Year/Month.
* **Labels:** 29 region, 17 channel, 220 customer, 2,659 SKU spellings -> 6 / 4 / 12 / 598.
* **Prices:** reference price per SKU x price period (incl. the Jul-Dec-2022 surcharge). Fixed x100, x10, **EUR booked as USD** (Europe x Direct OEM, Q1-2022, ratio 0.89) and zero prices.
* **Units vs revenue:** revenue x10, units x10/x100, negative units (sign errors), missing units recovered from revenue/price; `-`/blank with price=0 and revenue=0 read as no order.
* **Stockout file:** 42 India Jul-Dec-2021 rows had ~10% of shipped units -> `Shipped_Units`; 26 missing stockout months added with that month's SKU price.
* **Missing != 0:** 332 rows with units and revenue both missing (LatAm ERP migration Mar-May 2023; 331 remain after one was refilled from the stockout file) and 930 missing months stay NaN; imputed for modelling only.
* **Macro:** duplicate 2022-06, 2019 growth stored as a fraction, PMI 4.79 typo, 5 gaps.
* **Master data:** BSS-018 sells before its launch date; **PMP-004 has a different Business_Unit than the rest of its family** (all 524 "BU contradicts master" train rows were this one SKU, so the master was wrong, not the transactions).
* Second audit of master/events/stockouts/test: customers and channels in test match history for all 3,058 series, no test rows before launch, fill-rate differences are rounding.

## Anomalies: 16,784 register rows
Robust z-score vs a seasonal rolling-median baseline, classified as data error (fixed), stockout (listed/suspected, demand = requested), backorder catch-up,
early buying (Nov-Dec 2022 before the 9% January price rise), one-off order (>= 3x baseline, capped), real event (measured effect ratios in
`event_effects.csv`; non-events ~1.0), ordering-cycle zeros (monthly 2,396 / bi-monthly 437 / quarterly 240 series; 38 changed cycle), customer switches (23)
and lost accounts (16). ELA demand uplift from stockout correction: +49% (2021), +35% (2022).

## Model and backtest
Direct multi-horizon (h = 1..19), features known at the origin only: lags/rolling stats, seasonal lags and profiles, ordering-cycle phase, size of recent non-zero
orders, family x region growth, lifecycle, static attributes, macro YoY changes at lags 0/3/6, event flags. Target = demand / trailing-12m mean, L1 objective.
**Final P50 = average of tuned LightGBM and tuned CatBoost.** P10/P90 = LightGBM quantile models with conformal widening.

Rolling-origin backtest (2024-10, 2025-04, 2025-10; retrained at each origin; truth = unconstrained demand):

| Model | WAPE | Bias |
|---|---|---|
| **Ensemble LightGBM + CatBoost (final)** | **0.2847** | +0.021 |
| LightGBM (tuned) | 0.2856 | +0.023 |
| CatBoost (tuned) | 0.2859 | +0.019 |
| Seasonal naive | 0.3525 | +0.012 |
| 12m avg x seasonal idx | 0.4900 | +0.019 |
| Croston-SBA | 0.5336 | -0.171 |

The final model is **19.2% better than seasonal naive**. By horizon: h1 0.243, h6 0.273, h12 0.286, h19 0.291.
Calibrated P10-P90 covers 82.4% of backtest actuals. A future-peeking smooth oracle scores WAPE 0.32 on monthly series, so the data is noisy and gains are small.

### Model selection (what was tried)
Model zoo at the first origin (`model_zoo_origin_2024-10.csv`): CatBoost 0.2845, LightGBM L1 0.2892, XGBoost 0.2955, Random Forest 0.2983, ExtraTrees 0.3000, LightGBM with
Huber/Tweedie/Poisson/L2 0.299-0.310, ETS 0.363, AdaBoost 0.401, Ridge 0.434, Theta 0.445, TSB 0.498, ADIDA 0.500. SVM was not run (does not scale to this many rows).
L1 is the best objective, as expected for WAPE. Statistical and linear models ignore ordering-cycle phase and drivers and lose clearly.

Feature work (LightGBM, first origin): new order-size and growth features 0.2892 -> 0.2861; dropping all macro features 0.2951; more training rows or rounds gave no gain.

Optuna (time-based validation on origins 2023-02/2023-08, which end before the reporting origins): LightGBM 0.2921 -> 0.2911 (19 trials), XGBoost 0.2942 -> 0.2919 (20), CatBoost 0.3025 -> 0.2962 (6).
Tuned LightGBM: num_leaves=33, learning_rate=0.0858, min_data_in_leaf=91, feature_fraction=0.68, bagging_fraction=0.622, lambda_l1=1.59, lambda_l2=3.31, max_bin=63, n_estimators=229. Tuned CatBoost: depth=4, learning_rate=0.12, l2_leaf_reg=15.8, iterations=411.

Leaderboard over the 3 origins (ensemble weights fitted leave-one-origin-out):

| Model | WAPE pooled | Bias | 2024-10 | 2025-04 | 2025-10 |
|---|---|---|---|---|---|
| Ensemble: LightGBM + CatBoost (tuned) | 0.2855 | +0.022 | 0.2838 | 0.2955 | 0.2730 |
| Ensemble: average of 5 ML models | 0.2855 | +0.025 | 0.2845 | 0.2953 | 0.2725 |
| Ensemble: weights fitted leave-one-origin-out | 0.2856 | +0.022 | 0.2841 | 0.2954 | 0.2734 |
| Ensemble: LightGBM + CatBoost + XGBoost (tuned) | 0.2858 | +0.026 | 0.2847 | 0.2953 | 0.2733 |
| CatBoost (Optuna-tuned) | 0.2860 | +0.015 | 0.2841 | 0.2957 | 0.2748 |
| LightGBM (default L1) | 0.2862 | +0.028 | 0.2861 | 0.2973 | 0.2698 |
| LightGBM (Optuna-tuned) | 0.2870 | +0.029 | 0.2857 | 0.2976 | 0.2731 |
| CatBoost (default MAE) | 0.2874 | +0.019 | 0.2857 | 0.2964 | 0.2764 |
| XGBoost (Optuna-tuned) | 0.2878 | +0.033 | 0.2880 | 0.2960 | 0.2752 |
| LightGBM, previous feature set | 0.2880 | +0.030 | 0.2902 | 0.2983 | 0.2693 |
| Seasonal naive | 0.3525 | +0.012 | 0.3482 | 0.3575 | 0.3520 |

Honest reading: every strong model sits within a 0.002 WAPE band, tuning barely generalised (tuned LightGBM is not better than default pooled), and ensembles beat the best single model by
only ~0.0005. The ensemble was kept because it is no worse, has lower bias and is more stable across origins.

## Special cases in the forecast
* **Lost accounts** (16 series, 8+ zero months) -> 0. **After EOL / before launch** -> 0 (EOL month allowed).
* **Launches** (PMP-020, PTC-029, THM-012): ramp curve from 6 historic successor pairs x predecessor run-rate, P10/P90 = 0.5x/1.8x; predecessors run down to 0.56x between launch and EOL.
* **Planned Orion Driveline NA shutdown (Jul-Aug 2027):** x0.15 (analogue: Nexon strike, measured 0.145). Change `ORION_SHUTDOWN_FACTOR` in `src/final.py` if better information exists.
* **Prices:** 2026 list price x1.045 (2027), x1.04 more (2028) for revenue views.
* **Hierarchy:** SKU P50 is bottom-up, so family/region/total forecasts add up exactly; quantiles do not add (aggregate bands assume independent SKU errors).

## Headline
19-month P50 forecast: **2.72M units / USD 2.19B** (2027: 1.72M units).

## Accuracy across the hierarchy (bottom-up, so levels add up)
| Level | Final model WAPE | Seasonal naive WAPE |
|---|---|---|
| SKU x Region (leaf) | 0.285 | 0.358 |
| SKU | 0.180 | 0.218 |
| Family x Region | 0.084 | 0.106 |
| Family | 0.067 | 0.092 |
| Region | 0.060 | 0.080 |
| Total | 0.052 | 0.077 |

Month-to-month noise cancels when SKUs are summed, so the forecast is most reliable where budgets are set. Figures: `docs/backtest_accuracy.png`, `docs/forecast_total.png`, `docs/anomaly_types.png`.

![forecast](docs/forecast_total.png)
![accuracy](docs/backtest_accuracy.png)

## What drives the model, and what-if scenarios
LightGBM gain importance by group: Seasonal history 93.5%, Recent level / orders 1.6%, Macro indicators 1.4%, Static attributes 1.3%, Growth trend 0.9%, Lifecycle 0.7%, Ordering cycle 0.3%, Horizon 0.3%. The forecast is mainly a strong seasonal model that knows each series' ordering cycle; macro indicators add a little.
What-if (final models re-run with a shocked indicator over the forecast months; effect on the 19-month total):

| Scenario | Change |
|---|---|
| Auto production growth +3 pp | +0.10% |
| Auto production growth -3 pp | -0.12% |
| EV adoption index +10% | +0.16% |
| New vehicle orders index +5 | +0.23% |
| New vehicle orders index -5 | -0.86% |
| PMI +3 points | +0.56% |
| PMI -3 points | -0.97% |
| Raw material cost +10% | +0.10% |

These are sensitivities, not predictions: macro effects are small and unstable.

## Dashboard tabs
Executive overview, Data health, Demand explorer, Anomaly monitor, Forecast & accuracy, Stockouts & lost sales, Exceptions, Macro drivers, Lifecycle & procurement, What-if, Download.
Each tab has a "How to read this tab" note. All tabs share the sidebar filters (with a Reset button). Colours are fixed per family, region, channel, powertrain and anomaly type so a category looks the same on every tab; the light theme is in `.streamlit/config.toml`.

## Reproducibility and checks
`python run_pipeline.py` twice gives an identical `submission.csv` (verified). `pytest -q` runs 9 checks: no duplicate keys, canonical labels, revenue = units x price,
one price per SKU-month, submission format, no sales after EOL, hierarchy adds up, what-if and importance outputs, file profiles, structural breaks and EV shift.

## Deploy the dashboard (Streamlit Community Cloud)
1. Push the repo to GitHub (`.gitignore` already excludes raw data and caches; keep `data/clean/`, about 20 MB).
2. On share.streamlit.io choose the repo, branch `main`, main file `app/dashboard.py`. `app/requirements.txt` is the lean dependency list for the app.
3. The free tier has limited memory. If the app runs out of memory, run it locally (`streamlit run app/dashboard.py`) or share screenshots.

## Requirement coverage (Core / Advanced / Expert, as in the problem statement)
| Workstream | Item | Where |
|---|---|---|
| 1 Cleaning | Core: profile all files; standardise labels and dates; de-duplicate; one clean row per Date-SKU-Region; units x price = revenue; unit and currency errors; missing rows vs zeros; clean indicators | `src/clean.py`; `data_quality_report.json` (`file_profiles`, `issues`); `clean_sales.parquet`; `macro_clean.csv` |
| | Advanced/Expert: tested one-command pipeline; machine-readable data-quality report | `run_pipeline.py`, `tests/` (9 checks), `data_quality_report.json` |
| 2 Anomalies | Core: flag outliers, errors vs real events, anomaly register | `anomaly_register.csv` (16,784 rows: type, reason, action) |
| | Advanced: structural breaks, early buying, holidays, stockouts, unconstrained demand | `structural_breaks.csv`, `event_effects.csv` (incl. holidays), `panel.parquet` (`Demand_Unconstrained`) |
| | Expert: ordering-cycle changes, customer switches, lost accounts, master data vs transactions | `series_profile.csv`, `customer_switches.csv`, `master_data_issues.csv` |
| 3 Features | Core: calendar, lags, rolling stats, intermittency class | `src/model.py`; `series_profile.csv` (ADI, CV2, class) |
| | Advanced: which indicator leads which family and at what lag; event and lifecycle features | `macro_lag_heatmap.csv`; `early_buy`, `post_dip`, `age`, `to_eol` features |
| | Expert: is the lag structure stable; the shift to electric vehicles | `macro_lag_stability.csv`; `ev_shift.csv` |
| 4 Forecasting | Core: 2 baselines + a better model, time-based backtest | seasonal naive, 12m average x seasonal index, LightGBM/CatBoost; `backtest_metrics.csv` |
| | Advanced: intermittent methods, global ML model, rolling-origin backtest with 19-month horizon | Croston (3-origin backtest), TSB/ADIDA/ETS/Theta (model zoo); 3 origins |
| | Expert: launches via Replaces_SKU, EOL, events in the window, P10/P50/P90, coherent forecasts | `src/final.py`; `forecast.parquet`; bottom-up hierarchy |
| 5 Dashboard | Core: the 5 required views, two parts (training data / prediction), shared filters, history and forecast on one timeline | tab names show the part; `app/dashboard.py` |
| | Advanced/Expert: optional views | macro heatmap, what-if, procurement from P90, lifecycle, stockouts and lost sales, exception list, data download (all 7). Polished; deployment steps documented but **not deployed** |

## Limitations
* Backtest truth for stockout months is itself estimated; new-launch ramps rest on 6 historic pairs; the shutdown factor on one analogue.
* Customer/channel filters do not apply to backtest accuracy (stored per SKU x region).
* Differences between top models are within noise; the what-if view (e.g. PMI -3) is not built because macro effects are small and unstable.
