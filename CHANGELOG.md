# VoltWise changelog

Plain-language log of what changed and why. Newest first.
To go back to the original version at any time: `git checkout v1-original`.

---

## v2 (branch `v2-improvements`, started 2026-12-10)

### Why v2 exists
After the first version, a review of the data and the app found four problems:
1. **The app's model was broken.** `best_model_exogenous.pkl` was saved with a different XGBoost version than the app uses (2.0.3).
   It lost its starting value, so it predicted about -0.6 kW at night (hidden by a clip to 0) and **every daytime forecast was about 30% too low**.
2. **Some training labels were not real.** The inverter logger was down on many weekends from mid-October and all of 16-23 December.
   Those hours had been filled by hand and with a seasonal median. Filling the *inputs* is fine; filling the *thing you predict* teaches the model fake answers.
3. **Night irradiance was filled with daytime values.** The seasonal median put 180 to 320 W/m² of "sun" into the night.
4. **The model was tested with perfect weather.** The notebook used the station's measured weather, but the app uses forecasts, which are often wrong.

### Step 0: freeze the original
- Tag `v1-original` = the app exactly as it was (commit 23a6965). Nothing on `main` was changed.

### Step 1: save the analysis (commit 6d0fc01)
- `data/BDD_to_Edam.xlsx`: the original raw export, untouched.
- `notebooks/02_time_series_analysis.ipynb`: cleans the raw export from scratch and analyses it as a time series.
  - `--` in the power column = 0 when there is no sun (< 10 W/m²), = **logger outage** when there is sun. Outage hours are **dropped, not filled**.
  - Weather gaps filled per variable, chosen by a test (hide known values, fill them back, measure the error): irradiance = 0 at night + neighbouring hours; temperature, humidity, wind = linear interpolation.
  - STL decomposition (daily cycle strength 0.92), ADF + KPSS stationarity tests, ACF/PACF, time-ordered validation (`TimeSeriesSplit`), "same as yesterday" baseline.
- `experiments/`: scripts that test old vs new with **real past forecasts** from Open-Meteo (what the app would have seen), 15 Oct 2024 to 16 Jan 2025.
  - Found: old and new pipelines tie (MAE about 0.16 kW); even power = k × irradiance does as well. **The weather forecast is the bottleneck**, not the model.

### Step 2: better weather input (commit 0a11c27, `experiments/weather_test.py`)
- Compared the 4 weather models against the station. GFS overestimates the sun by about 61 W/m² and pulled the average up.
- **Decision: average of ECMWF + Météo-France only.** Lowest irradiance error, power MAE 0.161 kW, total energy within 0.4%.
- Tried a bias correction learned on summer: it made winter worse, so it is not used.

### Step 3: model choice (commit 3c95cd1, `experiments/model_choice.py`)
- Monthly backtest (train on everything before a month, test that month, Aug to Jan).
- **Decision: Random Forest trained on forecast weather.** Best every month, average error 0.177 kW vs 0.198 (XGBoost) and 0.204 (k × irradiance).
  It learns from forecasts, the same kind of input the app gives it, so it learns to live with forecast errors.
- **Fallback: power = k × irradiance** (k ≈ 0.00405 kW per W/m²), used automatically if the model file cannot load.

### Step 4: the app uses the new model (commit c70d96f + display fixes)
- `train_final_model.py`: trains the Random Forest on all clean data and saves `models/pv_rf_forecast.joblib` + `models/model_meta.json`
  (features, training period, fallback k, library version). Rerun it to retrain.
- `model_utils.py`: new features (hour as sin/cos, wind, humidity, temperature, irradiance, irradiance × temperature), no day-of-week.
  Below 10 W/m² the prediction is 0. Automatic fallback to k × irradiance.
- `weather_api.py`: uses ECMWF + Météo-France. The model gets the **next hour's** weather values because Open-Meteo labels an hour by its end
  (value at 11:00 = 10:00 to 11:00) while the plant data labels it by its start.
- `config.py`: model paths, weather models, feature list, fallback k.
- Old `best_model_exogenous.pkl` moved to `experiments/legacy/` (only the comparison scripts use it); `project_model.pkl` removed.
- Display fixes:
  - Forecast is now **hourly** (was every 3 hours); daily energy = sum of 24 hourly values (3-hour steps were off by up to ±1.5 kWh/day).
  - "24h average" now really averages 24 hours (it averaged 48).
  - "Current conditions" shows the weather **now**, not the model's next-hour input.
  - Temperature label: cool weather is good for PV (panels lose about 0.4% per °C above 25 °C); the old "15-35 °C optimal" warning was wrong for solar.
- Checked in the browser: night 0 kW, clear December noon about 3.3 kW (the plant's real value), 13.6 kWh for a partly cloudy December day
  (real December/January days: 12 to 21 kWh).

### Step 5: notebook 02 holds every result
- `notebooks/02_time_series_analysis.ipynb` sections 7-13: Model 1 (time only) vs Model 2 (+ weather) old vs new,
  residuals, the forecast-weather test (broken .pkl), one change at a time, weather source choice, monthly backtest, final pipeline.

### Step 6: docs
- README: v2 model, features, how to retrain, project structure.

### Still to do
- Decide whether to merge `v2-improvements` into `main`.
