import os, time, math, requests
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

# Configuration
API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
LAT, LON = -6.2088, 106.8456  # Jakarta
START, END = "2024-01-01", "2024-12-31"
WEATHER_CSV = "jakarta_weather_2024_daily.csv"
MERGED_CSV = "sales_weather_daily_for_looker.csv"
MODEL_PATH = "rf_sales_weather_model.joblib"

def get_with_retry(url, params=None, max_retries=5, backoff=2, timeout=30):
    attempt = 0
    while True:
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                attempt += 1
                if attempt > max_retries:
                    raise RuntimeError(f"Max retries exceeded. Status: {r.status_code}")
                sleep_s = backoff ** attempt
                print(f"Status {r.status_code}, retrying in {sleep_s}s...")
                time.sleep(sleep_s)
                continue
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        except requests.RequestException as e:
            attempt += 1
            if attempt > max_retries:
                raise
            sleep_s = backoff ** attempt
            print(f"Request error: {e}. Retrying in {sleep_s}s...")
            time.sleep(sleep_s)

def ping_onecall(api_key, lat, lon):
    test_day = pd.to_datetime("2024-06-15")
    ts = int((test_day + pd.Timedelta(hours=12)).timestamp())
    url = "https://api.openweathermap.org/data/3.0/onecall/timemachine"
    params = {"lat": lat, "lon": lon, "dt": ts, "appid": api_key, "units": "metric"}
    r = requests.get(url, params=params, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"API validation failed: {r.status_code}")
    return True

def fetch_openweather_range(lat, lon, api_key, start_date, end_date, sleep_between=0.8):
    if not api_key:
        raise ValueError("API key is required")

    dates = pd.date_range(pd.to_datetime(start_date), pd.to_datetime(end_date), freq="D")
    rows = []

    for dt in tqdm(dates, desc="Fetching weather data"):
        unix_ts = int((dt + pd.Timedelta(hours=12)).timestamp())
        url = "https://api.openweathermap.org/data/3.0/onecall/timemachine"
        params = {"lat": lat, "lon": lon, "dt": unix_ts, "appid": api_key, "units": "metric"}

        try:
            r = get_with_retry(url, params=params)
            data = r.json()
        except Exception as e:
            print(f"Error fetching {dt.date()}: {e}")
            break

        hourly = data.get("data", [])
        temps, wx_list = [], []
        precip_mm = 0.0

        for h in hourly:
            if "temp" in h: 
                temps.append(h["temp"])
            
            if "rain" in h: 
                if isinstance(h["rain"], dict):
                    precip_mm += float(h["rain"].get("1h", 0) or 0)
                else:
                    precip_mm += float(h["rain"] or 0)
            
            if "snow" in h: 
                if isinstance(h["snow"], dict):
                    precip_mm += float(h["snow"].get("1h", 0) or 0)
                else:
                    precip_mm += float(h["snow"] or 0)
            
            if h.get("weather"): 
                wx_list.append(h["weather"][0].get("main"))

        rows.append({
            "date": dt.date(),
            "temp_mean": float(np.mean(temps)) if temps else np.nan,
            "temp_min": float(np.min(temps)) if temps else np.nan,
            "temp_max": float(np.max(temps)) if temps else np.nan,
            "precip_mm": float(precip_mm),
            "dominant_weather": pd.Series(wx_list).mode().iloc[0] if len(wx_list) > 0 else np.nan
        })

        time.sleep(sleep_between)

    return pd.DataFrame(rows)

def load_or_fetch_weather():
    if os.path.exists(WEATHER_CSV):
        tmp = pd.read_csv(WEATHER_CSV)
        if len(tmp) >= 360 and {"date", "temp_mean", "temp_min", "temp_max", "precip_mm"}.issubset(tmp.columns):
            print(f"Using existing weather data ({len(tmp)} rows)")
            return tmp
        else:
            print("Existing weather file incomplete, re-fetching...")

    print("Validating API access...")
    ping_onecall(API_KEY, LAT, LON)

    raw = fetch_openweather_range(LAT, LON, API_KEY, START, END)
    if len(raw) < 360:
        raise RuntimeError(f"API returned insufficient data: {len(raw)} rows")

    raw.to_csv(WEATHER_CSV, index=False)
    print(f"Weather data saved ({len(raw)} rows)")
    return raw

def create_merged_dataset(sales, weather):
    weather["date"] = pd.to_datetime(weather["date"]).dt.date
    merged = pd.merge(sales[["date", "Date", "Sales"]], weather, on="date", how="left")

    # Add time features
    merged["day_of_week"] = pd.to_datetime(merged["date"]).dt.dayofweek.astype("int8")
    merged["is_weekend"] = (merged["day_of_week"] >= 5).astype("int8")
    merged["month"] = pd.to_datetime(merged["date"]).dt.month.astype("int8")
    merged["precip_binary"] = (merged["precip_mm"] > 0.1).astype("int8")

    # Fill missing values
    merged = merged.fillna({
        "temp_mean": merged["temp_mean"].mean(),
        "temp_min": merged["temp_min"].mean(),
        "temp_max": merged["temp_max"].mean(),
        "precip_mm": 0.0,
        "dominant_weather": "Unknown"
    })

    # Final cleanup
    numeric_cols = merged.select_dtypes(include=[np.number]).columns
    merged[numeric_cols] = merged[numeric_cols].fillna(0)
    string_cols = merged.select_dtypes(include=['object']).columns
    merged[string_cols] = merged[string_cols].fillna('Unknown')

    # Reorder columns
    final_cols = [
        "date", "Date", "Sales",
        "temp_mean", "temp_min", "temp_max", "precip_mm", "precip_binary",
        "dominant_weather", "day_of_week", "is_weekend", "month"
    ]
    merged = merged[[c for c in final_cols if c in merged.columns]].sort_values("date").reset_index(drop=True)
    
    assert merged.isna().sum().sum() == 0, "Dataset still contains null values"
    return merged

def train_model(merged):
    target_col = "Sales"
    y = pd.to_numeric(merged[target_col], errors="coerce")

    # Prepare features
    num_feats = merged.drop(columns=["date", "Date", target_col, "dominant_weather"], errors="ignore")
    for c in num_feats.columns:
        num_feats[c] = pd.to_numeric(num_feats[c], errors="coerce")

    wx_ohe = pd.get_dummies(merged.get("dominant_weather", pd.Series(dtype="object")), 
                           prefix="wx", dummy_na=True)
    X = pd.concat([num_feats, wx_ohe], axis=1)

    # Clean data
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = y.fillna(0.0)

    # Validate data types
    bad_cols = X.select_dtypes(include=["object"]).columns.tolist()
    if bad_cols:
        raise TypeError(f"Non-numeric columns found: {bad_cols}")

    # Train model
    X_train, X_test, y_train, y_test = train_test_split(
        X.astype(float), y.astype(float), test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"RMSE: {mean_squared_error(y_test, y_pred, squared=False):.2f}")
    print(f"MAE:  {mean_absolute_error(y_test, y_pred):.2f}")
    print(f"R2:   {r2_score(y_test, y_pred):.3f}")

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    return model

def main():
    # Load sales data
    sales = pd.read_csv("sales_clean_2024.csv", parse_dates=["Date"])
    sales["date"] = sales["Date"].dt.date
    sales["Sales"] = pd.to_numeric(sales["Sales"], errors="coerce").fillna(0.0).round(2)

    # Load or fetch weather data
    weather = load_or_fetch_weather()

    # Create merged dataset
    merged = create_merged_dataset(sales, weather)
    merged.to_csv(MERGED_CSV, index=False)
    print(f"Merged dataset saved to {MERGED_CSV} ({len(merged)} rows)")

    # Train model
    model = train_model(merged)

if __name__ == "__main__":
    main()