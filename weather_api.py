"""
Weather API Integration for PV Production Dashboard
Fetches weather data and forecast from Open-Meteo (free, no API key needed)
"""
import requests
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

from config import WEATHER_MODELS, WIND, HUMIDITY, TEMPERATURE, IRRADIANCE

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_VARS = ("temperature_2m,relative_humidity_2m,wind_speed_10m,cloud_cover,weather_code,precipitation,"
               "global_tilted_irradiance")
# Irradiance on a tilted panel, like the model's "Irradiation transitoire pente" feature
PANEL_TILT = 30      # degrees
PANEL_AZIMUTH = 0    # 0 = facing the equator (south in the northern hemisphere)
# Forecast models to average: ECMWF + Meteo-France, the most accurate pair for Sfax (experiments/weather_test.py)
MODELS = WEATHER_MODELS
MODEL_VARS = ('global_tilted_irradiance', 'temperature_2m', 'relative_humidity_2m', 'wind_speed_10m')


def _model_weather(hourly: Dict, i: int) -> Dict:
    """Weather the model uses for hour i. Open-Meteo labels an hour by its END (value at 11:00 = 10:00-11:00)
    while the plant data labels it by its START, so the model was trained with the next hour's values."""
    j = min(i + 1, len(hourly['time']) - 1)
    return {var: hourly[var][j] for var in MODEL_VARS}

# WMO weather codes -> (condition, description), same style as before
WMO_CODES = {
    0: ("Clear", "clear sky"), 1: ("Clear", "mainly clear"), 2: ("Clouds", "partly cloudy"),
    3: ("Clouds", "overcast"), 45: ("Fog", "fog"), 48: ("Fog", "depositing rime fog"),
    51: ("Drizzle", "light drizzle"), 53: ("Drizzle", "drizzle"), 55: ("Drizzle", "dense drizzle"),
    56: ("Drizzle", "freezing drizzle"), 57: ("Drizzle", "dense freezing drizzle"),
    61: ("Rain", "light rain"), 63: ("Rain", "rain"), 65: ("Rain", "heavy rain"),
    66: ("Rain", "freezing rain"), 67: ("Rain", "heavy freezing rain"),
    71: ("Snow", "light snow"), 73: ("Snow", "snow"), 75: ("Snow", "heavy snow"), 77: ("Snow", "snow grains"),
    80: ("Rain", "light showers"), 81: ("Rain", "showers"), 82: ("Rain", "violent showers"),
    85: ("Snow", "snow showers"), 86: ("Snow", "heavy snow showers"),
    95: ("Thunderstorm", "thunderstorm"), 96: ("Thunderstorm", "thunderstorm with hail"),
    99: ("Thunderstorm", "thunderstorm with heavy hail"),
}


def _condition(code) -> Tuple[str, str]:
    return WMO_CODES.get(int(code or 0), ("Clouds", "unknown"))


def _average_models(hourly: Dict) -> Dict:
    """Merge per-model hourly columns (e.g. temperature_2m_gfs_seamless) into one averaged column per variable.
    Numbers are averaged over the models that have a value; the weather code is the one most models agree on."""
    merged = {'time': hourly['time']}
    for var in HOURLY_VARS.split(','):
        cols = [hourly[f"{var}_{m}"] for m in MODELS if f"{var}_{m}" in hourly]
        values = []
        for i in range(len(hourly['time'])):
            vals = [c[i] for c in cols if c[i] is not None]
            if not vals:
                values.append(None)
            elif var == 'weather_code':
                # most common code; on a tie, the more severe (higher) one
                values.append(max(set(vals), key=lambda v: (vals.count(v), v)))
            else:
                values.append(round(sum(vals) / len(vals), 1))
        merged[var] = values
    return merged


class WeatherDataFetcher:
    """Fetch and process weather data from Open-Meteo"""
    
    def __init__(self, api_key: str = ""):
        # Open-Meteo needs no key; the argument stays so older calls keep working
        self._coords = {}
    
    def _locate(self, city: str, country_code: str = "") -> Tuple[float, float]:
        """City name -> (latitude, longitude). Raises LookupError ('404') if not found."""
        key = (city.lower(), country_code.upper())
        if key in self._coords:
            return self._coords[key]
        params = {'name': city, 'count': 10, 'language': 'en', 'format': 'json'}
        if country_code:
            params['countryCode'] = country_code.upper()
        response = requests.get(GEOCODE_URL, params=params, timeout=10)
        response.raise_for_status()
        results = response.json().get('results') or []
        if not results:
            raise LookupError(f"404 Not Found: no location named '{city}'"
                              + (f" in {country_code.upper()}" if country_code else ""))
        place = results[0]
        self._coords[key] = (place['latitude'], place['longitude'])
        return self._coords[key]
    
    def _fetch(self, city: str, country_code: str, forecast_days: int) -> Dict:
        lat, lon = self._locate(city, country_code)
        params = {
            'latitude': lat, 'longitude': lon,
            'current': 'temperature_2m',  # only used for the local "now" time
            'hourly': HOURLY_VARS, 'models': ','.join(MODELS),
            'wind_speed_unit': 'ms', 'timezone': 'auto', 'forecast_days': forecast_days,
            'tilt': PANEL_TILT, 'azimuth': PANEL_AZIMUTH if lat >= 0 else 180,
        }
        response = requests.get(FORECAST_URL, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        # Open-Meteo returns one column per model and its "current" block uses a single model,
        # so build both from the model-averaged hourly data (current = nearest hour)
        hourly = _average_models(data['hourly'])
        now = datetime.fromisoformat(data['current']['time'])
        nearest = (now + timedelta(minutes=30)).replace(minute=0)
        i = hourly['time'].index(nearest.strftime('%Y-%m-%dT%H:%M'))
        data['hourly'] = hourly
        data['current'] = {'time': data['current']['time'],
                           **{var: hourly[var][i] for var in HOURLY_VARS.split(',')},
                           'model_weather': _model_weather(hourly, i)}
        return data
    
    def get_current_weather(self, city: str, country_code: str = "") -> Dict:
        """
        Fetch current weather for a location
        
        Args:
            city: City name
            country_code: ISO 3166 country code (optional)
        
        Returns:
            Dictionary with weather data
        """
        try:
            cur = self._fetch(city, country_code, 1)['current']
            condition, description = _condition(cur.get('weather_code'))
            return {
                'status': 'success',
                'data': {
                    'temperature': cur['temperature_2m'],
                    'humidity': cur['relative_humidity_2m'],
                    'wind_speed': cur['wind_speed_10m'],
                    'description': description,
                    'condition': condition,
                    'clouds': cur['cloud_cover'],
                    'irradiance': cur.get('global_tilted_irradiance'),
                    'model_weather': cur['model_weather'],
                    'timestamp': datetime.fromisoformat(cur['time'])
                }
            }
        except (requests.exceptions.RequestException, LookupError, KeyError, ValueError) as e:
            return {'status': 'error', 'message': str(e)}
    
    def get_forecast(self, city: str, country_code: str = "", hours: int = 48) -> Dict:
        """
        Fetch weather forecast for the next hours, in 3-hour steps (as the dashboard expects)
        
        Args:
            city: City name
            country_code: ISO 3166 country code (optional)
            hours: Number of hours to forecast
        
        Returns:
            Dictionary with forecast data
        """
        try:
            data = self._fetch(city, country_code, min(16, hours // 24 + 2))
            h = data['hourly']
            now = datetime.fromisoformat(data['current']['time'])
            forecast_data = []
            for i, t in enumerate(h['time']):
                ts = datetime.fromisoformat(t)
                if ts <= now or ts.hour % 3 != 0:
                    continue
                if len(forecast_data) >= hours // 3:
                    break
                condition, description = _condition(h['weather_code'][i])
                forecast_data.append({
                    'timestamp': ts,
                    'temperature': h['temperature_2m'][i],
                    'humidity': h['relative_humidity_2m'][i],
                    'wind_speed': h['wind_speed_10m'][i],
                    'description': description,
                    'condition': condition,
                    'clouds': h['cloud_cover'][i],
                    'rain': h['precipitation'][i] or 0,
                    'irradiance': (h.get('global_tilted_irradiance') or [None] * len(h['time']))[i],
                    'model_weather': _model_weather(h, i),
                })
            
            return {
                'status': 'success',
                'data': forecast_data
            }
        except (requests.exceptions.RequestException, LookupError, KeyError, ValueError) as e:
            return {'status': 'error', 'message': str(e)}
    
    def estimate_irradiation(self, cloud_percentage: float, hour: int) -> float:
        """
        Estimate irradiation based on cloud coverage and hour of day
        This is a simplified model - in production use a proper solar irradiation model
        
        Args:
            cloud_percentage: Cloud coverage 0-100%
            hour: Hour of day (0-23)
        
        Returns:
            Estimated irradiation in W/m²
        """
        # Base irradiation curve for clear sky (simplified)
        if hour < 6 or hour > 18:
            base_irradiation = 0
        elif 6 <= hour < 9:
            base_irradiation = (hour - 6) * 100
        elif 9 <= hour < 12:
            base_irradiation = 300 + (hour - 9) * 100
        elif 12 <= hour < 15:
            base_irradiation = 600 + (hour - 12) * 50
        elif 15 <= hour < 18:
            base_irradiation = 750 - (hour - 15) * 100
        else:
            base_irradiation = 0
        
        # Apply cloud reduction factor
        cloud_reduction = 1 - (cloud_percentage / 100) * 0.9
        estimated = base_irradiation * max(cloud_reduction, 0)
        
        return max(estimated, 0)
    
    def format_for_model(self, weather_data: Dict) -> Dict:
        """
        Format weather data into the model's input columns (see model_utils.ModelManager.prepare_features)

        Args:
            weather_data: Weather data dictionary from get_current_weather / get_forecast

        Returns:
            Dictionary with the hour and the raw weather columns, named as in the plant data
        """
        timestamp = weather_data['timestamp']
        hour = timestamp.hour
        mw = weather_data.get('model_weather') or {
            'global_tilted_irradiance': weather_data.get('irradiance'), 'temperature_2m': weather_data['temperature'],
            'relative_humidity_2m': weather_data['humidity'], 'wind_speed_10m': weather_data['wind_speed']}

        # Forecast irradiance from Open-Meteo, or a rough estimate from cloud cover if missing
        irradiation = mw.get('global_tilted_irradiance')
        if irradiation is None:
            irradiation = self.estimate_irradiation(weather_data['clouds'], hour)

        return {
            'hour': hour,
            WIND: mw.get('wind_speed_10m') or 0,
            HUMIDITY: mw.get('relative_humidity_2m') or 0,
            TEMPERATURE: mw.get('temperature_2m') or 0,
            IRRADIANCE: irradiation,
            'timestamp': timestamp,
            'weather_condition': weather_data['condition'],
            'cloud_coverage': weather_data['clouds']
        }

def get_weather_data(city: str, country_code: str = "") -> Tuple[Dict, Dict]:
    """
    Convenience function to fetch current weather and forecast
    
    Args:
        city: City name
        country_code: ISO 3166 country code (optional)
    
    Returns:
        Tuple of (current_weather, forecast)
    """
    fetcher = WeatherDataFetcher()
    current = fetcher.get_current_weather(city, country_code)
    forecast = fetcher.get_forecast(city, country_code)
    return current, forecast
