"""
Configuration for the PV Production Dashboard
"""
import os
from dotenv import load_dotenv

# Force reload environment variables
load_dotenv(override=True)

# API Configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-lightning:free")

# Weather comes from Open-Meteo (no key), see weather_api.py

# Model Configuration (v2, see train_final_model.py and experiments/)
MODEL_PATH = "models/pv_rf_forecast.joblib"      # Random Forest trained on forecast weather
MODEL_META_PATH = "models/model_meta.json"       # features, training info, fallback k
# Fallback if the model file cannot be loaded: power (kW) = k x tilted irradiance (W/m²)
FALLBACK_K = 0.00406

# Open-Meteo forecast models averaged for the weather input (best pair in experiments/weather_test.py)
WEATHER_MODELS = ["ecmwf_ifs025", "meteofrance_seamless"]

# Raw weather columns, named as in the plant data
WIND, HUMIDITY = 'Vitesse vent(m/s)', 'Humidité ambiante(%RH)'
TEMPERATURE, IRRADIANCE = 'Température ambiante(℃)', 'Irradiation transitoire pente(W/㎡)'

# Model features, in order
FEATURE_COLUMNS = ['hour_sin', 'hour_cos', WIND, HUMIDITY, TEMPERATURE, IRRADIANCE, 'irr_x_temp']

# Below this irradiance the inverter does not produce (seen in the plant data)
MIN_IRRADIANCE = 10  # W/m²

# Weather conditions mapping
WEATHER_CONDITIONS = {
    'sunny': ['Clear', 'Sunny'],
    'cloudy': ['Clouds', 'Overcast'],
    'rainy': ['Rain', 'Drizzle'],
    'stormy': ['Thunderstorm'],
    'snowy': ['Snow']
}

# Decision thresholds
IRRADIATION_THRESHOLD_HIGH = 500  # W/m²
IRRADIATION_THRESHOLD_MEDIUM = 200  # W/m²
TEMPERATURE_RANGE = (5, 45)  # Optimal temperature range in Celsius
