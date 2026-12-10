"""
Model loading and prediction (v2)
Main model: Random Forest trained on Open-Meteo forecast weather (train_final_model.py).
Fallback:   power = k x irradiance, used if the model file cannot be loaded.
"""
import json
import math
from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd

from config import (FEATURE_COLUMNS, MODEL_PATH, MODEL_META_PATH, FALLBACK_K, MIN_IRRADIANCE,
                    WIND, HUMIDITY, TEMPERATURE, IRRADIANCE)

ROOT = Path(__file__).resolve().parent


class PhysicalModel:
    """power (kW) = k x tilted irradiance (W/m²). Simple, cannot break on a library update."""

    def __init__(self, k: float):
        self.k = k

    def predict(self, X: pd.DataFrame):
        return (X[IRRADIANCE] * self.k).to_numpy()


class ModelManager:
    """Loads the production model, with the physical model as automatic fallback."""

    def __init__(self, model_path: str = MODEL_PATH):
        self.meta = self._load_meta()
        self.fallback = PhysicalModel(self.meta.get('fallback_k_kw_per_wm2', FALLBACK_K))
        try:
            self.model = joblib.load(ROOT / model_path)
            self.model_type = 'random_forest'
            self.description = "Random Forest model loaded"
            print(f"[OK] Loaded {model_path}")
        except Exception as e:
            print(f"[WARN] Could not load {model_path} ({e}); using the physical fallback k x irradiance")
            self.model = self.fallback
            self.model_type = 'physical_fallback'
            self.description = "Fallback model (k × irradiance)"

    @staticmethod
    def _load_meta() -> Dict:
        try:
            return json.loads((ROOT / MODEL_META_PATH).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {}

    @staticmethod
    def prepare_features(weather_data: Dict) -> pd.DataFrame:
        """Weather from WeatherDataFetcher.format_for_model -> one row of model features."""
        hour = weather_data['hour']
        irr = float(weather_data.get(IRRADIANCE) or 0)
        temp = float(weather_data.get(TEMPERATURE) or 0)
        row = {
            'hour_sin': math.sin(2 * math.pi * hour / 24),
            'hour_cos': math.cos(2 * math.pi * hour / 24),
            WIND: float(weather_data.get(WIND) or 0),
            HUMIDITY: float(weather_data.get(HUMIDITY) or 0),
            TEMPERATURE: temp,
            IRRADIANCE: irr,
            'irr_x_temp': irr * temp,
        }
        return pd.DataFrame([row])[FEATURE_COLUMNS]

    def predict(self, weather_data: Dict) -> float:
        """Predicted DC power in kW for one hour."""
        X = self.prepare_features(weather_data)
        if X[IRRADIANCE].iloc[0] < MIN_IRRADIANCE:
            return 0.0  # no sun, the inverter is off
        try:
            prediction = float(self.model.predict(X)[0])
        except Exception as e:
            print(f"[WARN] Prediction error ({e}); using the physical fallback")
            prediction = float(self.fallback.predict(X)[0])
        return max(0.0, prediction)

    def predict_batch(self, weather_data_list: List[Dict]) -> List[float]:
        return [self.predict(w) for w in weather_data_list]


class DemoPredictionEngine:
    """Rough heuristic, only used if no model at all is available."""

    @staticmethod
    def predict(weather_data: Dict) -> float:
        return max(0.0, float(weather_data.get(IRRADIANCE) or 0) * FALLBACK_K)

    @staticmethod
    def predict_batch(weather_data_list: List[Dict]) -> List[float]:
        return [DemoPredictionEngine.predict(d) for d in weather_data_list]
