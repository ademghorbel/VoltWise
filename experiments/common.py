"""Shared setup for the experiments: clean data (same code as notebook 02), Open-Meteo past forecasts,
the old app model, the old pipeline retrained, and the new no-lag model.
Used by forecast_test.py, ablation.py, model_comparison.py (run them from anywhere with the .venv python)."""
import contextlib, io, os, json, ssl, urllib.request, urllib.parse, warnings
from pathlib import Path
import certifi, joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error as MAE, mean_squared_error as MSE, r2_score as R2
warnings.filterwarnings('ignore')
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'experiments' / 'results'; OUT.mkdir(exist_ok=True)
CACHE = REPO / 'experiments' / 'cache'; CACHE.mkdir(exist_ok=True)
os.chdir(REPO)

# ---- 1. clean data exactly like notebook 02 (cells up to imputation) ----
nb = json.load(open(REPO / 'notebooks' / '02_time_series_analysis.ipynb', encoding='utf-8'))
src = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
g = {'display': lambda *a, **k: None}
plt.show = lambda *a, **k: None
with contextlib.redirect_stdout(io.StringIO()):   # the notebook cells print a lot
    for s in src:
        exec(s, g)
        if 'assert clean[WEATHER]' in s:
            break
clean, TARGET, WEATHER, IRR, TEMP, HUM, WIND = (g[k] for k in ['clean', 'TARGET', 'WEATHER', 'IRR', 'TEMP', 'HUM', 'WIND'])
night_hours = g['night_hours']
split, end = pd.Timestamp('2024-10-15'), clean.index.max()

# ---- 2. fetch forecasts (cached) ----
ctx = ssl.create_default_context(cafile=certifi.where())
def get(base, params):
    url = base + '?' + urllib.parse.urlencode(params)
    return json.load(urllib.request.urlopen(url, context=ctx, timeout=120))

base_p = dict(latitude=34.74, longitude=10.76, start_date='2024-10-15', end_date=end.strftime('%Y-%m-%d'),
              timezone='Africa/Tunis', wind_speed_unit='ms', tilt=30, azimuth=0)
VARS = ['global_tilted_irradiance', 'temperature_2m', 'relative_humidity_2m', 'wind_speed_10m']
MODELS = ['ecmwf_ifs025', 'gfs_seamless', 'icon_seamless', 'meteofrance_seamless']
cache = CACHE / 'forecast_cache.json'
if cache.exists():
    raw = json.loads(cache.read_text())
else:
    raw = {'app': get('https://historical-forecast-api.open-meteo.com/v1/forecast',
                      dict(base_p, hourly=','.join(VARS), models=','.join(MODELS))),
           'dayahead': get('https://previous-runs-api.open-meteo.com/v1/forecast',
                           dict(base_p, hourly=','.join(v + '_previous_day1' for v in VARS)))}
    cache.write_text(json.dumps(raw))

def to_frame(h, cols_for):
    t = pd.to_datetime(h['time'])
    f = pd.DataFrame(index=t)
    for var, name in zip(VARS, [IRR, TEMP, HUM, WIND]):
        cols = cols_for(var)
        f[name] = pd.DataFrame({c: h[c] for c in cols if c in h}, index=t).astype(float).mean(axis=1)
    return f

wx = {'Météo mesurée (station, idéal)': clean[WEATHER].loc[split:end],
      'Prévision app (moyenne 4 modèles)': to_frame(raw['app']['hourly'], lambda v: [f'{v}_{m}' for m in MODELS]),
      'Prévision J-1 (la veille)': to_frame(raw['dayahead']['hourly'], lambda v: [f'{v}_previous_day1'])}
for k in list(wx)[1:]:
    # Open-Meteo labels an hour by its END (value at 11:00 = mean 10:00-11:00); the station labels by its START
    wx[k] = wx[k].shift(-1, freq='h').reindex(clean.loc[split:end].index).interpolate(limit=3)

# sanity: time alignment between forecast and measured irradiance
meas = clean.loc[split:end, IRR]
print('Alignement (corrélation irradiance mesurée vs prévue, décalage en h):',
      {s: round(meas.corr(wx['Prévision app (moyenne 4 modèles)'][IRR].shift(s)), 3) for s in (-1, 0, 1)})

# old pipeline retrained correctly: BDDsfax labels (manual + seasonal median fill), seasonal-median weather, same params as the pkl
bdd = pd.read_excel(REPO / 'BDDsfax.xlsx').replace('--', np.nan).set_index('Heure')
bdd = bdd.apply(pd.to_numeric, errors='coerce').loc[:split - pd.Timedelta(hours=1)]
season_b = bdd.index.month.map({12:'W',1:'W',2:'W',3:'Sp',4:'Sp',5:'Sp',6:'Su',7:'Su',8:'Su',9:'A',10:'A',11:'A'})
for c in WEATHER: bdd[c] = bdd[c].fillna(bdd[c].groupby(season_b).transform('median'))
bdd[TARGET] = bdd[TARGET].fillna(0)

# ---- 3. models ----
old_model = joblib.load(REPO / 'experiments' / 'legacy' / 'best_model_exogenous.pkl')          # the model the app runs today
OLD_COLS = old_model.get_booster().feature_names
def old_X(w):
    X = pd.DataFrame({'hour': w.index.hour}, index=w.index)
    for c in WEATHER: X[c] = w[c]
    for d in ['Friday', 'Monday', 'Saturday', 'Sunday', 'Thursday', 'Tuesday', 'Wednesday']:
        X[f'day_{d}'] = (w.index.day_name() == d).astype(int)
    return X[OLD_COLS]

def new_X(w):
    X = pd.DataFrame(index=w.index)
    X['hour_sin'], X['hour_cos'] = np.sin(2*np.pi*w.index.hour/24), np.cos(2*np.pi*w.index.hour/24)
    for c in WEATHER: X[c] = w[c]
    X['irr_x_temp'] = w[IRR] * w[TEMP]
    return X

old_retrained = XGBRegressor(random_state=42, learning_rate=0.05, max_depth=3, n_estimators=200).fit(old_X(bdd[WEATHER]), bdd[TARGET])
tr = clean.loc[:split - pd.Timedelta(hours=1)]
tr = tr[tr[TARGET].notna()]
new_model = XGBRegressor(random_state=42, learning_rate=0.03, max_depth=5, n_estimators=400,
                         subsample=0.8, colsample_bytree=0.8).fit(new_X(tr[WEATHER]), tr[TARGET])

