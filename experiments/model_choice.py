"""Step 3: pick the final model, with the chosen weather source (ECMWF + Meteo-France average).
- Single split (train < 15 Oct, test 15 Oct -> 16 Jan), same as the other experiments
- Monthly backtest: for each month Aug -> Jan, train on everything before it, test on that month
Models trained on station weather unless the name says "appris sur prévision".
"""
from common import *
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

h = json.loads((CACHE / 'forecast_full.json').read_text())['hourly']
t = pd.to_datetime(h['time'])
CHOSEN = ['ecmwf_ifs025', 'meteofrance_seamless']
fc = pd.DataFrame(index=t)
for var, name in zip(VARS, [IRR, TEMP, HUM, WIND]):
    fc[name] = pd.DataFrame({f'{var}_{m}': h[f'{var}_{m}'] for m in CHOSEN}, index=t).astype(float).mean(axis=1)
fc = fc.shift(-1, freq='h').reindex(clean.index).interpolate(limit=3)   # Open-Meteo labels hours by their END

y = clean[TARGET]
lag24 = y.shift(24)

def phys_X(w):              # P = k*irr + k*gamma*irr*(T-25)  (panels lose output when hot)
    return pd.DataFrame({'irr': w[IRR], 'irr_dT': w[IRR] * (w[TEMP] - 25)}, index=w.index)

MODELS_ = {
    'Physique : P = k × irr':          (lambda w: w[[IRR]], lambda: LinearRegression(fit_intercept=False), 'station'),
    'Physique + chaleur : k × irr × (1 + γ(T−25))': (phys_X, lambda: LinearRegression(fit_intercept=False), 'station'),
    'Régression linéaire':             (new_X, lambda: LinearRegression(), 'station'),
    'Random Forest':                   (new_X, lambda: RandomForestRegressor(300, min_samples_leaf=5, random_state=42, n_jobs=-1), 'station'),
    'XGBoost petit (200, prof. 3)':    (new_X, lambda: XGBRegressor(random_state=42, learning_rate=0.05, max_depth=3, n_estimators=200), 'station'),
    'Random Forest appris sur prévision': (new_X, lambda: RandomForestRegressor(300, min_samples_leaf=5, random_state=42, n_jobs=-1), 'forecast'),
}

def evaluate(train_mask, test_mask):
    out = {}
    te = test_mask & y.notna() & fc.notna().all(axis=1)
    yy = y[te]; d = ~yy.index.hour.isin(night_hours)
    def sc(p):
        p = np.clip(np.asarray(p, float), 0, None)
        return MAE(yy, p), MAE(yy[d], p[d]), 100 * (p.sum() - yy.sum()) / yy.sum()
    ok_l = lag24[te].notna()
    pers = lag24[te].where(ok_l, 0)
    out['Persistance J-1 (sans météo)'] = sc(pers)
    for name, (feat, make, src) in MODELS_.items():
        W = clean[WEATHER] if src == 'station' else fc
        tr = train_mask & y.notna() & W.notna().all(axis=1)
        m = make().fit(feat(W[tr]), y[tr])
        out[name] = sc(m.predict(feat(fc[te])))
        if name.startswith('Physique +'):
            k, kg = m.coef_
            out['_coef'] = (k, kg / k)
    return out, len(yy)

# ---- single split ----
res, n = evaluate(clean.index < split, clean.index >= split)
coef = res.pop('_coef')
single = pd.DataFrame(res, index=['MAE', 'MAE jour', 'énergie %']).T.round(3)
pd.set_option('display.width', 200)
print(f'1) Split unique (test 15 oct. → 16 janv., {n} h valides, météo = prévision ECMWF + Météo-France)')
print(single.to_string())
print(f'   Modèle physique + chaleur : k = {coef[0]:.5f} kW par W/m², γ = {coef[1]*100:.2f} %/°C')

# ---- monthly backtest ----
rows = []
for month in pd.period_range('2024-08', '2025-01', freq='M'):
    start = month.start_time
    r, n = evaluate(clean.index < start, (clean.index >= start) & (clean.index <= month.end_time))
    r.pop('_coef', None)
    for name, (mae, maed, en) in r.items():
        rows.append({'mois': str(month), 'modèle': name, 'MAE': mae, 'énergie %': en, 'heures': n})
bt = pd.DataFrame(rows)
table = bt.pivot(index='modèle', columns='mois', values='MAE')
table['moyenne'] = table.mean(axis=1); table['écart-type'] = table.iloc[:, :-1].std(axis=1)
table['rang moyen'] = bt.assign(rang=bt.groupby('mois')['MAE'].rank()).groupby('modèle')['rang'].mean()
print('\n2) Backtest mensuel : MAE par mois (entraînement sur tout ce qui précède le mois)')
print(table.sort_values('moyenne').round(3).to_string())
en = bt.pivot(index='modèle', columns='mois', values='énergie %')
print('\n   Erreur d\'énergie mensuelle (%)')
print(en.round(1).to_string())

single.to_csv(OUT / 'model_choice_single_split.csv', encoding='utf-8-sig')
table.to_csv(OUT / 'model_choice_backtest.csv', encoding='utf-8-sig')
