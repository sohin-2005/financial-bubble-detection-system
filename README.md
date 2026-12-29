# Financial Bubble Detection System

A Streamlit dashboard that classifies the state of the Indian equity market
(NIFTY 50) as **Normal**, **Bubble**, or **Crash / High Risk**, by combining
technical indicators, macroeconomic series, and FinBERT news sentiment through
tree-based classifiers trained offline on 2008–2024 data.

---

## Quick start

```bash
cd financial-bubble-detection-system

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env              # optional — add free API keys
streamlit run app.py
```

Run everything from the project root — `app.py`, `data/`, `models/`, and `src/`
all live here.

The dashboard runs without any API keys: news falls back to public RSS feeds and
macro indicators come from the cached `data/exports/macro_daily.csv`.

> **macOS note:** XGBoost needs the OpenMP runtime. If `import xgboost` fails
> with `libxgboost.dylib could not be loaded`, run `brew install libomp`.

---

## Project structure

```
financial-bubble-detection-system/
├── app.py                      Streamlit dashboard — the only entry point (2362 lines)
│
├── src/
│   ├── __init__.py             Package docstring only
│   ├── data_ingestion.py       download_ticker() — tidy yfinance OHLCV frame
│   ├── zscore_labeling.py      compute_bsadf(), compute_zscore_labels()
│   │                             indicators + hybrid Z-score/BSADF labels
│   ├── news_fetcher.py         fetch_all_news() — NewsAPI + GNews + 5 RSS feeds
│   ├── sentiment_engine.py     FinBERTAnalyzer, compute_daily_sentiment(),
│   │                             merge_sentiment_with_prices()
│   │
│   └── training/               Offline pipeline that produced the models
│       ├── pipeline.py         Orchestrates DB setup → ingest → label → export
│       ├── database.py         SQLAlchemy engine + 4 PostgreSQL tables
│       ├── ingestion.py        Bulk OHLCV download → market_data; fetch_today()
│       ├── macro.py            GDP / CPI / repo-rate → macro_daily.csv
│       │                         (also called live by the dashboard)
│       ├── zscore.py           Full BSADF + hybrid/PSY labelling implementation
│       ├── label.py            relabel_with_direction() — relabel from the DB
│       ├── relabel.py          relabel_csv() — relabel an existing CSV export
│       ├── split.py            Chronological train / validation / test split
│       ├── train_rf.py         Random Forest training (18 features, SMOTE)
│       ├── train_xgb.py        XGBoost training (10 features, ADASYN)
│       │                         + walk-forward validation
│       ├── stacking.py         5-fold meta-learner over RF + XGB probabilities
│       ├── sanity_check.py     Known-event + test-set evaluation
│       ├── xgbpredict.py       Standalone XGBoost inference over the full series
│       ├── crash_detection.py  Standalone MACD-based crash experiment
│       ├── bubbletest.py       XGB-vs-stacking stress test on real/synthetic cases
│       ├── test_threshold.py   BSADF threshold sweep (reads the DB)
│       └── test_date.py        4-line yfinance availability check
│
├── data/
│   ├── raw/                    nifty50_raw.csv, nifty50_index.csv, NIFTY_50/BANK/
│   │                             IT/PHARMA.csv, SENSEX.csv, raw_news.csv  (legacy)
│   ├── processed/              nifty50_labeled / _merged / _with_sentiment /
│   │                             _raw_sentiment / _daily_sentiment.csv  (legacy)
│   ├── exports/                ← what the current pipeline actually reads/writes
│   │   ├── NIFTY50_labeled_202603211827.csv   4007 labelled rows
│   │   ├── NIFTY50_train.csv / _validation.csv / _test.csv
│   │   ├── nifty50_daily_sentiment.csv        train-period sentiment
│   │   ├── nifty50_validation_sentiment.csv
│   │   ├── nifty50_test_sentiment.csv
│   │   └── macro_daily.csv                    4854 daily macro rows
│   └── models/                 ← what the dashboard actually loads
│       ├── rf_model.pkl        RandomForest, 18 features
│       ├── xgb_model.pkl       XGBoost, 10 features
│       ├── label_encoder.pkl   Bubble=0, Crash=1, Normal=2
│       ├── rf_model_stats.json / xgb_model_stats.json
│       ├── stacking_scaler.pkl (unused — see "Known issues")
│       └── feature_cols.pkl    (stale 11-column list, unused)
│
├── models/                     Legacy artifacts from an earlier iteration
│   ├── stacking_ensemble.pkl   does not unpickle — see "Known issues"
│   ├── stacking_ensemble_version_a.pkl / _version_b.pkl
│   ├── scaler.pkl / scaler_version_a.pkl / scaler_version_b.pkl
│   ├── feature_cols.pkl / _version_a.pkl / _version_b.pkl
│   └── random_forest.pkl, xgboost.pkl
│
├── notebooks/amal_explore.ipynb        Single-cell DB exploration scratchpad
├── outputs/                            Legacy charts + feature-importance exports
│   ├── feature_importance.csv / .png   old 11-feature model
│   ├── feature_importance_v2.csv       old 26-feature VIX/sentiment model
│   ├── sentiment_price_divergence.png
│   └── bubble_analysis.html
├── reports/
│   ├── generate_word_doc.py            Regenerates the .docx from inline text
│   └── report_bubble_detection.docx
│
├── requirements.txt
├── .env.example
├── .gitignore
└── LICENSE                             MIT
```

**Legacy vs. current.** `data/raw/`, `data/processed/`, `outputs/`, and the whole
of `models/` come from an earlier iteration that used a different feature set
(`zscore`, `roc`, `bb_width`, `atr`, `macd_diff`, VIX/put-call sentiment). The
current pipeline reads and writes only `data/exports/` and `data/models/`.

---

## How it works

**1. Price and indicators** — `src/data_ingestion.py` pulls 3 years of daily
OHLCV data (`period = "3y"`). `src/zscore_labeling.py` derives rolling mean/std,
Z-score, log returns, RSI(14), MACD(12,26,9), PSY(12), and a BSADF score, then
assigns a baseline label: **Crash** when Z < −2, **Bubble** when the BSADF score
crosses its rolling 95th percentile (504-day window, 252 min periods) on a
positive return, with a Z > +2 fallback.

**2. Sentiment** — `src/news_fetcher.py` gathers headlines from NewsAPI, GNews,
and five RSS feeds (Yahoo NSEI, Livemint, Moneycontrol, two Reuters feeds), then
de-duplicates on title+link. `src/sentiment_engine.py` scores each headline with
FinBERT (`ProsusAI/finbert`), maps positive→`+score` / negative→`−score` /
neutral→`0`, and averages per day into `avg_polarity` plus a 3-day
`sentiment_momentum`.

**3. Macro** — `src/training/macro.py` builds a daily forward-filled series of
GDP growth (World Bank), CPI inflation (World Bank), and repo rate (FRED, with a
hardcoded RBI fallback). The dashboard rebuilds it automatically when
`data/exports/macro_daily.csv` is more than 24 hours old.

**4. Prediction** — Random Forest and XGBoost each produce a 3-class probability
vector, reordered to the label-encoder's class order. Those vectors are combined
(see "Known issues" for what actually runs today), then gated by confidence
thresholds that are deliberately stricter for the most recent 180 days:

| Class  | Recent 180 days                    | Older history                     |
|--------|------------------------------------|-----------------------------------|
| Crash  | p ≥ 0.97 **and** gap ≥ 0.30        | p ≥ 0.85 **and** gap ≥ 0.15       |
| Bubble | p ≥ 0.90 **and** gap ≥ 0.20        | p ≥ max(runner-up + 0.08, 0.78)   |
| Normal | falls through when p < 0.5         | falls through when p < 0.5        |

Anything failing its gate is demoted to Normal, so a single noisy day cannot flip
the headline market status. A Crash inside the recent window is renamed
**High Risk**. The banner is then derived from the raw probabilities:
CRASH ≥ 0.60, BUBBLE ≥ 0.60, WARNING ≥ 0.35, else SAFE.

**5. Display** — a scrolling live ticker tape, a market-status banner, six metric
cards (XGBoost F1, day change, Random Forest F1, RSI, sentiment, live NIFTY), a
feature snapshot, feature-contribution bars, and three tabs: **Price Analysis**
(candles with shaded bubble/crash regions + crash gauge + sentiment chart),
**Live News** (FinBERT-scored headlines), and **Statistics** (label distribution
pie, last-20-day table, CSV download).

Caching: prices 5 min, news/sentiment 10 min, live quotes 2 min, macro 24 h,
models once per session. Auto-refresh (opt-in toggle) reruns every 300 s.

---

## Results

### Dataset

Labelled export: **4007 rows, 2008-08-20 → 2024-12-30** (NIFTY50, `^NSEI`).
Split chronologically — never randomly.

| Split      | Rows | Date range              | Normal      | Bubble     | Crash     |
|------------|------|-------------------------|-------------|------------|-----------|
| Train      | 3021 | 2008-08-20 → 2020-12-31 | 2553 (84.5%)| 338 (11.2%)| 130 (4.3%)|
| Validation |  496 | 2021-01-01 → 2022-12-30 |  392 (79.0%)|  82 (16.5%)|  22 (4.4%)|
| Test       |  490 | 2023-01-02 → 2024-12-30 |  396 (80.8%)|  81 (16.5%)|  13 (2.7%)|
| **Total**  | 4007 | 2008-08-20 → 2024-12-30 | 3341        | 501        | 165       |

After dropping rows with missing features, the models see 454 validation and 448
test rows.

Class imbalance is handled on the training split only — SMOTE (`not majority`)
for Random Forest, ADASYN (Bubble→800, Crash→800) for XGBoost. Neither touches
validation or test.

### Model scores (macro F1)

| Model         | Features | Validation F1 | Test F1 | Source                    |
|---------------|----------|---------------|---------|---------------------------|
| Random Forest | 18       | **0.9098**    | **0.8833** | reproduced from `rf_model.pkl` |
| XGBoost       | 10       | 0.8805        | 0.9182  | `xgb_model_stats.json` ¹  |
| Stacking      | 6 (meta) | —             | —       | never produced ²          |

¹ Recorded by `train_xgb.py` at training time. Not re-verified here — XGBoost
could not be loaded in this environment (missing `libomp`).
² `stacking.py` crashes before saving; see "Known issues".

Both saved models clear the project's NFR1 target of macro F1 ≥ 0.85 on test.

### Random Forest — test set (448 rows, verified)

```
              precision    recall  f1-score   support

      Bubble      0.761     0.667     0.711        81
       Crash      1.000     1.000     1.000        10
      Normal      0.926     0.952     0.939       357

    accuracy                          0.902       448
   macro avg      0.896     0.873     0.883       448
weighted avg      0.898     0.902     0.899       448
```

Confusion matrix:

|              | pred Bubble | pred Crash | pred Normal |
|--------------|-------------|------------|-------------|
| **act Bubble** | 54        | 0          | 27          |
| **act Crash**  | 0         | 10         | 0           |
| **act Normal** | 17        | 0          | 340         |

Crash detection is perfect on the 10 test crash days; the whole error budget sits
in Bubble↔Normal confusion (27 missed bubbles, 17 false bubbles).

### Feature sets

| Model | Features |
|-------|----------|
| Random Forest (18) | `zscore_value`, `log_return`, `rsi`, `macd`, `macd_signal`, `macd_hist`, `realized_vol_10d`, `realized_vol_63d`, `vol_ratio`, `drawdown`, `trend_21d`, `price_accel`, `ret_skew_21d`, `ret_kurt_21d`, `vol_zscore`, `gdp_growth`, `cpi_inflation`, `repo_rate` |
| XGBoost (10) | `zscore_value`, `log_return`, `rsi`, `macd`, `macd_signal`, `macd_hist`, `daily_sentiment_index`, `gdp_growth`, `cpi_inflation`, `repo_rate` |

Random Forest deliberately excludes `daily_sentiment_index`; only XGBoost
consumes sentiment. The exported sentiment files are **not** constant zero
(train 2008-01-29→2020-12-31, σ ≈ 0.225; validation σ ≈ 0.135; test σ ≈ 0.099) —
the "constant zero" comment in `train_rf.py` is stale.

The CSVs in `outputs/` are feature importances for the **old** 11- and
26-feature models in `models/`, not for the current RF/XGB pair.

---

## Model artifacts

The dashboard resolves models in this order, taking the first path that exists:

| Artifact       | First choice                       | Fallback                          | Status |
|----------------|------------------------------------|-----------------------------------|--------|
| Stacking model | `models/stacking_ensemble.pkl`     | `data/models/stacking_model.pkl`  | ❌ neither loads |
| Meta scaler    | `models/scaler.pkl`                | `data/models/stacking_scaler.pkl` | ⚠️ never reached |
| Feature list   | `models/feature_cols.pkl`          | —                                 | ⚠️ stale, never reached |
| Label encoder  | `models/label_encoder.pkl`         | `data/models/label_encoder.pkl`   | ✅ fallback used |
| Random Forest  | `data/models/rf_model.pkl`         | —                                 | ⚠️ loads, but see below |
| XGBoost        | `data/models/xgb_model.pkl`        | —                                 | ✅ used |

`models/*_version_a.pkl` and `*_version_b.pkl` are earlier training runs kept for
comparison; nothing loads them automatically.

---

## Known issues

These are verified against the checked-in artifacts, not speculation. Every
failure is swallowed by a `try/except`, so the dashboard still renders — it just
runs on fewer models than the architecture describes.

**1. The stacking ensemble never loads.** `models/stacking_ensemble.pkl` was
pickled from a module `src.stacking_ensemble` that no longer exists in the repo,
so both `joblib.load` and `pickle.load` raise `ModuleNotFoundError`. The
fallback `data/models/stacking_model.pkl` was never written (see issue 3), and
`models/scaler.pkl` expects 11 features while the meta-features are 6, so it
could not be used even if the model loaded. `app.py` catches this and leaves
`ensemble = None`; `apply_model_predictions()` then falls back to averaging the
base-model probabilities.

**2. Random Forest is silently dropped at inference.** `app.py` builds a
19-element `rf_features` list (it includes `psy_12`), but `rf_model.pkl` was
trained on the 18 features in `train_rf.py` (no `psy_12`). The length check
fails, `app.py` falls through to the 11-element `xgb_features` list, and
`predict_proba` raises `X has 11 features, but RandomForestClassifier is
expecting 18`. The exception is caught, `rf_probs` stays `None`.

> **Net effect:** the live dashboard's labels come from **XGBoost alone**
> (10 legacy features), not from an RF+XGB stacking ensemble.

**3. `stacking.py` crashes before saving.** Its `FEATURES_RF` has 19 entries
(with `psy_12`). Inside the K-fold loop it refits RF, so that part works, but the
test step reloads the saved 18-feature `rf_model.pkl` and calls it with 19
columns → `ValueError`. This runs *after* the meta-model is fit and *before*
`joblib.dump`, which is why `data/models/stacking_model.pkl` does not exist.

**4. `sanity_check.py` cannot be imported.** It does
`from stacking import predict_stacked`, but `stacking.py` defines no
`predict_stacked`. Same for `bubbletest.py`, which loads the missing
`data/models/stacking_model.pkl`.

**5. Undocumented / missing training dependencies.** `database.py` needs
`DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT`, `DB_NAME` — none are in
`.env.example`. It also builds a `postgresql+psycopg2://` URL, but `psycopg2` is
not in `requirements.txt`. Only the `src/training` scripts touch the database;
the dashboard does not.

Fixing 1–3 is a matter of aligning one feature list: add `psy_12` to
`train_rf.py`'s `FEATURES` and retrain, or drop it from `app.py`'s `rf_features`
and `stacking.py`'s `FEATURES_RF`.

---

## Retraining

The training scripts resolve most paths relative to the current working
directory, so run them from inside `src/training`. They also need a reachable
PostgreSQL instance for the ingest/label steps.

```bash
cd src/training
python pipeline.py        # DB setup + ingest + BSADF label + export CSV
python split.py           # chronological train/val/test split
python train_rf.py        # -> rf_model.pkl, rf_model_stats.json
python train_xgb.py       # -> xgb_model.pkl, xgb_model_stats.json + walk-forward
python stacking.py        # fit the meta-learner (currently fails — see above)
python sanity_check.py    # evaluate (currently fails — see above)
```

`pipeline.py` accepts `--ticker`, `--ticker_id`, `--start`, `--end`, `--window`.
Its defaults (`2019-01-01 → 2024-12-31`) do **not** match the checked-in export,
which covers 2008-08-20 → 2024-12-30; pass `--start 2008-01-01` to reproduce it.

---

## Configuration

Set in `.env`. All dashboard keys are optional:

| Variable                | Used by                | Purpose                                     |
|-------------------------|------------------------|---------------------------------------------|
| `NEWS_API_KEY`          | `src/news_fetcher.py`  | NewsAPI `/everything` + `/top-headlines`    |
| `GNEWS_API_KEY`         | `src/news_fetcher.py`  | GNews search                                |
| `FRED_API_KEY`          | `src/training/macro.py`| FRED repo-rate series (falls back if unset) |
| `SHOW_MACRO_FRESHNESS`  | `app.py`               | Set to `1` to show macro file age in the UI |
| `DB_USER` `DB_PASSWORD` `DB_HOST` `DB_PORT` `DB_NAME` | `src/training/database.py` | PostgreSQL connection — **training pipeline only** |

Analysis parameters are fixed near the top of `app.py`:
`period = "3y"`, `window = 30`, `news_days = 7`.

---

## License

MIT — see [LICENSE](LICENSE).
