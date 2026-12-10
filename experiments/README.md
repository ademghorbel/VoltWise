# Experiments (v2)

Tests run on 2026-12-10 to decide how to improve VoltWise. Test period: 15 Oct 2024 to 16 Jan 2025,
scored on the real inverter DC power (outage hours excluded). Weather = Open-Meteo **past forecasts** for Sfax,
i.e. what the app would have seen, not the station's measured weather.

| Script | Question |
|---|---|
| `forecast_test.py` | Old app model (`best_model_exogenous.pkl`) vs old pipeline retrained vs new no-lag model, with forecast weather |
| `ablation.py` | From the old pipeline to the new one, one change at a time, same tree settings |
| `model_comparison.py` | Is XGBoost needed? vs power = k x irradiance, linear regression, Random Forest, persistence |

`common.py` holds the shared setup (data cleaning taken from `notebooks/02_time_series_analysis.ipynb`, forecast download, models).
Forecasts are cached in `cache/` (not committed); tables and plots go to `results/`.

Run (from any folder):

```
.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.venv\Scripts\python.exe experiments\forecast_test.py
```

Key findings:
- The saved `.pkl` is broken under xgboost 2.0.3: it predicts about -0.6 kW at night and runs about 30% low in daytime.
- With forecast weather, old and new pipelines tie (MAE about 0.16 to 0.17 kW), and power = k x irradiance does as well as XGBoost.
- The weather forecast is the bottleneck: MAE 0.08 with measured weather vs 0.16 with forecast weather.
