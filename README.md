# Weather & Daily Sales

**Jakarta, 2024 · A data engineering and regression case study**

Can weather and calendar features explain variations in daily sales? This project joins a synthetic sales dataset with historical weather observations, builds a BI-ready table and evaluates a Random Forest model. Created by Clavino Ourizqi Rachmadi for the CarbonEthics Data Engineer internship assessment.

> Sales records represent the fictional PT ABC, not confidential operational data or actual company revenue. This is an educational experiment, not a validated demand forecast.

[Open the analysis notebook](weather_sales_analysis.ipynb) · [View the Python pipeline](weather_sales_2024.py) · [Explore the merged CSV](data/sales_weather_daily_for_looker.csv) · [Portfolio case study](https://clavinorach.vercel.app/projects/weather-sales-correlation-jakarta) · [Original Looker Studio report](https://datastudio.google.com/reporting/e5656563-3f02-457f-a250-3c76651415ba) (access depends on sharing)

## Data pipeline

```mermaid
flowchart LR
    A["Clean synthetic sales CSV"] --> C["Join by date"]
    B["Cached OpenWeather records"] --> C
    P["OpenWeather API (optional refresh)"] --> B
    C --> D["Clean, impute, calendar features"]
    D --> E["BI-ready daily CSV"]
    D --> F["One-hot encode weather"]
    F --> G["Random 80/20 split"]
    G --> H["Random Forest, 200 trees"]
    H --> I["Evaluation + joblib model"]
```

The notebook's saved run processed 366 daily records across January–December 2024, with 12 columns in the merged dataset. The pipeline derives day of week, weekend, month and precipitation indicators; weather categories are one-hot encoded for training. It caches weather data, retries temporary HTTP failures and exports data for Looker Studio or other BI tools.

## Monthly patterns

The chart uses monthly average synthetic sales and temperature from the committed 366-row CSV, each indexed to its full-year daily average (100). Sales is the first line; temperature is the second. Both series are normalized for visual comparison only.

```mermaid
xychart-beta
    title "Monthly averages (2024 mean = 100)"
    x-axis [Jan, Feb, Mar, Apr, May, Jun, Jul, Aug, Sep, Oct, Nov, Dec]
    y-axis "Index" 95 --> 105
    line [101.8, 99.3, 96.5, 101.6, 99.9, 103.1, 99.0, 100.4, 98.4, 101.7, 99.0, 99.4]
    line [98.3, 98.6, 98.0, 99.3, 102.5, 99.2, 99.9, 100.7, 100.9, 103.7, 99.3, 99.4]
```

## What the experiment found

| Metric | Saved notebook result |
| --- | ---: |
| RMSE | 93.49 |
| MAE | 79.34 |
| R² | −0.257 |

These are the values recorded in the notebook's output, not a newly run benchmark. A negative R² means the model underperformed a constant test-set mean benchmark. Therefore the results do **not** establish useful forecasting accuracy; they demonstrate the end-to-end pipeline and highlight where further modeling is needed.

**Leading features** from the same saved run (Random Forest impurity-based importance, rounded):

| Feature | Share of feature importance |
| --- | --- |
| Month | `████████████████████` 19.82% |
| Precipitation (mm) | `███████████████` 15.03% |
| Day of week | `██████████████` 13.68% |
| Minimum temperature | `██████████████` 13.60% |
| Maximum temperature | `█████████████` 12.95% |
| Mean temperature | `█████████████` 12.65% |

Importance is not evidence of causation. Before operational use, add a chronological holdout, compare against a naive baseline, move preprocessing within the training split, and test on representative data. The notebook's existing random split is not a forward-looking forecast evaluation.

## Reproduce the analysis

Python 3.11 or 3.12 recommended. The notebook uses the older `mean_squared_error(..., squared=False)` API, so install a compatible scikit-learn version.

```bash
git clone https://github.com/clavinorach/weather_sales_analysis.git
cd weather_sales_analysis
python -m venv .venv
# Activate the virtual environment for your OS.
python -m pip install pandas numpy "scikit-learn>=1.4,<1.6" requests tqdm joblib jupyter
jupyter notebook weather_sales_analysis.ipynb
```

The supplied weather CSV already contains 366 rows and satisfies the script's cache check; no API key should be needed to run against the committed data. Refreshing the weather data instead requires your own [OpenWeather API](https://openweathermap.org/api) credentials and historical API access. Set `OPENWEATHER_API_KEY` in your environment, not in source code. Historical requests sample the configured timestamp per date, so these records should not be treated as an independently validated full-day weather aggregate.

For the standalone script, run from the data directory because it uses working-directory-relative filenames:

```bash
cd data
python ../weather_sales_2024.py
```

The notebook and script regenerate the merged CSV and model artifact; use a separate working copy if you want to retain the committed outputs. Prefer retraining to loading serialized models across incompatible scikit-learn versions.

## Files and tools

| Path | Purpose |
| --- | --- |
| [weather_sales_analysis.ipynb](weather_sales_analysis.ipynb) | Data exploration, integration and recorded evaluation |
| [weather_sales_2024.py](weather_sales_2024.py) | Standalone processing and training script |
| [data/sales_pt_abc_2024.csv](data/sales_pt_abc_2024.csv) | Original synthetic case-study sales |
| [data/sales_clean_2024.csv](data/sales_clean_2024.csv) | Cleaned sales |
| [data/jakarta_weather_2024_daily.csv](data/jakarta_weather_2024_daily.csv) | Cached weather observations |
| [data/sales_weather_daily_for_looker.csv](data/sales_weather_daily_for_looker.csv) | BI-ready data |
| [data/rf_sales_weather_model.joblib](data/rf_sales_weather_model.joblib) | Saved estimator |

Python · Pandas · NumPy · scikit-learn · Requests · Jupyter · Joblib

The notebook contains saved tables and printed model results rather than a dashboard screenshot. This repository is provided for educational and assessment purposes.
