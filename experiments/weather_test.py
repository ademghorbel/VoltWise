"""Step 2: which weather input gives the best power forecast?
1. Irradiance forecast quality per Open-Meteo model vs the station (MAE, bias, correlation).
2. Power error per weather source, with the same simple model (power = k x irradiance) trained on station data.
3. Bias correction (MOS): learn forecast -> measured irradiance on May-Oct, apply on Oct-Jan.
4. Train the power model directly on FORECAST weather (what the app actually receives).
"""
from common import *
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

start = clean.index.min().strftime('%Y-%m-%d')
cache_full = CACHE / 'forecast_full.json'
FVARS = VARS + ['cloud_cover']
if cache_full.exists():
    full = json.loads(cache_full.read_text())
else:
    full = get('https://historical-forecast-api.open-meteo.com/v1/forecast',
               dict(base_p, start_date=start, hourly=','.join(FVARS), models=','.join(MODELS)))
    cache_full.write_text(json.dumps(full))

h = full['hourly']
t = pd.to_datetime(h['time'])
def source(cols_for):
    f = pd.DataFrame(index=t)
    for var, name in zip(FVARS, [IRR, TEMP, HUM, WIND, 'cloud']):
        f[name] = pd.DataFrame({c: h[c] for c in cols_for(var) if c in h}, index=t).astype(float).mean(axis=1)
    # Open-Meteo labels an hour by its END, the station by its START
    return f.shift(-1, freq='h').reindex(clean.index).interpolate(limit=3)

sources = {m.split('_')[0].upper(): source(lambda v, m=m: [f'{v}_{m}']) for m in MODELS}
sources['MOYENNE 4 (app actuelle)'] = source(lambda v: [f'{v}_{m}' for m in MODELS])
sources['ECMWF + METEOFRANCE (choisi)'] = source(lambda v: [f'{v}_{m}' for m in ['ecmwf_ifs025', 'meteofrance_seamless']])
sources['ECMWF + METEOFRANCE + ICON'] = source(lambda v: [f'{v}_{m}' for m in ['ecmwf_ifs025', 'meteofrance_seamless', 'icon_seamless']])

y = clean[TARGET]
meas_irr = g['df'][IRR]                                   # station irradiance, NOT imputed
is_tr, is_te = clean.index < split, clean.index >= split
day = ~clean.index.hour.isin(night_hours)

# ---- 1. irradiance quality (test period, daytime, measured hours only) ----
rows = []
for name, s in sources.items():
    ok = is_te & day & meas_irr.notna() & s[IRR].notna()
    err = s.loc[ok, IRR] - meas_irr[ok]
    rows.append({'source': name, 'MAE irr (W/m²)': err.abs().mean(), 'biais (W/m²)': err.mean(),
                 'corrélation': s.loc[ok, IRR].corr(meas_irr[ok])})
print('1) Qualité de l\'irradiance prévue (test, heures de jour)')
print(pd.DataFrame(rows).set_index('source').round(2).to_string())

# ---- 2/3/4. power error ----
tr_ok = is_tr & y.notna()
k_model = LinearRegression(fit_intercept=False).fit(clean.loc[tr_ok, [IRR]], y[tr_ok])   # P = k x irr, station data

def mos_features(s):
    X = pd.DataFrame(index=s.index)
    X['irr'], X['cloud'] = s[IRR], s['cloud']
    X['irr_x_cloud'] = s[IRR] * s['cloud'] / 100
    X['hs'], X['hc'] = np.sin(2*np.pi*s.index.hour/24), np.cos(2*np.pi*s.index.hour/24)
    return X

def score(pred, ok):
    yy, p = y[ok], np.clip(pred, 0, None)
    d = ~yy.index.hour.isin(night_hours)
    return {'MAE': MAE(yy, p), 'MAE jour': MAE(yy[d], p[d]), 'énergie %': 100 * (p.sum() - yy.sum()) / yy.sum()}

rows = []
for name, s in sources.items():
    te_ok = is_te & y.notna() & s.notna().all(axis=1)
    # 2) raw forecast into P = k x irr
    rows.append({'source': name, 'méthode': 'brute, P = k×irr', **score(k_model.predict(s.loc[te_ok, [IRR]].values.reshape(-1, 1)), te_ok)})
    # 3) MOS: correct the forecast irradiance with the station (train period only)
    m_ok = is_tr & meas_irr.notna() & s.notna().all(axis=1)
    for mname, mos in [('MOS linéaire', LinearRegression()),
                       ('MOS Random Forest', RandomForestRegressor(200, min_samples_leaf=10, random_state=42, n_jobs=-1))]:
        mos.fit(mos_features(s[m_ok]), meas_irr[m_ok])
        irr_corr = np.clip(mos.predict(mos_features(s[te_ok])), 0, None)
        rows.append({'source': name, 'méthode': f'{mname}, P = k×irr', **score(k_model.predict(irr_corr.reshape(-1, 1)), te_ok)})
    # 4) power model trained directly on the forecast weather
    p_ok = is_tr & y.notna() & s.notna().all(axis=1)
    feats = lambda f: new_X(f[WEATHER]).assign(cloud=f['cloud'])
    for mname, mdl in [('P = k×irr appris sur prévision', LinearRegression(fit_intercept=False)),
                       ('XGBoost petit appris sur prévision', XGBRegressor(random_state=42, learning_rate=0.05, max_depth=3, n_estimators=200)),
                       ('Random Forest appris sur prévision', RandomForestRegressor(300, min_samples_leaf=5, random_state=42, n_jobs=-1))]:
        Xa = s[[IRR]] if 'k×irr' in mname else feats(s)
        mdl.fit(Xa[p_ok], y[p_ok])
        rows.append({'source': name, 'méthode': mname, **score(mdl.predict(Xa[te_ok]), te_ok)})

res = pd.DataFrame(rows).set_index(['source', 'méthode']).round(3)
pd.set_option('display.width', 200)
print('\n2-4) Erreur sur la puissance (test 15 oct. → 16 janv., kW)')
print(res.to_string())
res.to_csv(OUT / 'weather_test_results.csv', encoding='utf-8-sig')
best = res['MAE'].idxmin()
print('\nMeilleur :', best, res.loc[best].to_dict())
print('Référence actuelle (moyenne 4, brute) :', res.loc[('MOYENNE 4 (app actuelle)', 'brute, P = k×irr')].to_dict())
