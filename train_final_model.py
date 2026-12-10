"""Train the VoltWise production model (v2).

Model    : Random Forest trained on Open-Meteo FORECAST weather (ECMWF + Meteo-France average),
           so it learns from the same kind of input the app gives it (see experiments/model_choice.py).
Fallback : power = k x irradiance, k fitted on the station data (used if the Random Forest cannot load).
Data     : data/BDD_to_Edam.xlsx cleaned like notebooks/02 (outage hours excluded), May 2024 -> Jan 2025.

Run:  .venv\\Scripts\\python.exe train_final_model.py
Out:  models/pv_rf_forecast.joblib, models/model_meta.json
"""
import json, sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / 'experiments'))
from common import clean, TARGET, WEATHER, IRR, TEMP, HUM, WIND, CACHE, get, base_p, VARS  # noqa: E402

import joblib, numpy as np, pandas as pd, sklearn  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402

from config import FEATURE_COLUMNS, WEATHER_MODELS, MODEL_PATH, MODEL_META_PATH  # noqa: E402

# ---- forecast weather for the whole period (same request as experiments/weather_test.py) ----
cache = CACHE / 'forecast_full.json'
if cache.exists():
    full = json.loads(cache.read_text())
else:
    full = get('https://historical-forecast-api.open-meteo.com/v1/forecast',
               dict(base_p, start_date=clean.index.min().strftime('%Y-%m-%d'),
                    hourly=','.join(VARS + ['cloud_cover']), models='ecmwf_ifs025,gfs_seamless,icon_seamless,meteofrance_seamless'))
    cache.write_text(json.dumps(full))
h = full['hourly']
t = pd.to_datetime(h['time'])
fc = pd.DataFrame(index=t)
for var, name in zip(VARS, [IRR, TEMP, HUM, WIND]):
    fc[name] = pd.DataFrame({m: h[f'{var}_{m}'] for m in WEATHER_MODELS}, index=t).astype(float).mean(axis=1)
# Open-Meteo labels an hour by its END, the station by its START: station hour t <-> forecast t+1
fc = fc.shift(-1, freq='h').reindex(clean.index).interpolate(limit=3)


def features(w: pd.DataFrame) -> pd.DataFrame:
    """Same features as model_utils.ModelManager.prepare_features."""
    X = pd.DataFrame(index=w.index)
    X['hour_sin'] = np.sin(2 * np.pi * w.index.hour / 24)
    X['hour_cos'] = np.cos(2 * np.pi * w.index.hour / 24)
    for c in [WIND, HUM, TEMP, IRR]:
        X[c] = w[c]
    X['irr_x_temp'] = w[IRR] * w[TEMP]
    return X[FEATURE_COLUMNS]


y = clean[TARGET]
ok = y.notna() & fc.notna().all(axis=1)
rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1)
rf.fit(features(fc[ok]), y[ok])

ok_k = y.notna()
k = float(LinearRegression(fit_intercept=False).fit(clean.loc[ok_k, [IRR]], y[ok_k]).coef_[0])

Path(MODEL_PATH).parent.mkdir(exist_ok=True)
joblib.dump(rf, REPO / MODEL_PATH, compress=3)
meta = {
    'model': 'RandomForestRegressor(n_estimators=300, min_samples_leaf=5)',
    'trained_on': 'Open-Meteo forecast weather, average of ' + ' + '.join(WEATHER_MODELS),
    'features': FEATURE_COLUMNS,
    'training_period': [str(y[ok].index.min()), str(y[ok].index.max())],
    'training_hours': int(ok.sum()),
    'fallback_k_kw_per_wm2': k,
    'sklearn_version': sklearn.__version__,
    'backtest_mae_kw': 0.177,
    'backtest_note': 'experiments/model_choice.py, monthly backtest Aug 2024 - Jan 2025',
    'trained': str(date.today()),
}
(REPO / MODEL_META_PATH).write_text(json.dumps(meta, indent=2), encoding='utf-8')
print(f'Saved {MODEL_PATH} ({ok.sum()} hours) and {MODEL_META_PATH}; fallback k = {k:.5f} kW per W/m²')
