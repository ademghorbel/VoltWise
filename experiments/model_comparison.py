"""Is XGBoost needed? Compare with k x irradiance, linear regression, Random Forest and persistence."""
from common import *
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
y = clean.loc[split:end, TARGET]
tr = clean.loc[:split - pd.Timedelta(hours=1)]; tr = tr[tr[TARGET].notna()]
Xtr, ytr = new_X(tr[WEATHER]), tr[TARGET]
models = {
 'Physique : P = k × irradiance': ('irr', LinearRegression(fit_intercept=False)),
 'Régression linéaire (toutes features)': ('all', LinearRegression()),
 'Random Forest': ('all', RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1)),
 'XGBoost petit (200, prof. 3)': ('all', XGBRegressor(random_state=42, learning_rate=0.05, max_depth=3, n_estimators=200)),
 'XGBoost grand (400, prof. 5)': ('all', XGBRegressor(random_state=42, learning_rate=0.03, max_depth=5, n_estimators=400, subsample=.8, colsample_bytree=.8)),
}
cols = lambda X, k: X[[IRR]] if k == 'irr' else X
for k,(fs,m) in models.items(): m.fit(cols(Xtr,fs), ytr)
rows = []
for wn in ['Prévision app (moyenne 4 modèles)', 'Prévision J-1 (la veille)', 'Météo mesurée (station, idéal)']:
    w = wx[wn]; ok = y.notna() & w.notna().all(axis=1); yy = y[ok]; day = ~yy.index.hour.isin(night_hours)
    lag = clean[TARGET].shift(24).reindex(yy.index); okl = lag.notna()
    rows.append({'météo': wn, 'modèle': 'Persistance J-1 (sans météo)', 'MAE': MAE(yy[okl], lag[okl]), 'MAE jour': MAE(yy[okl & day], lag[okl & day]), 'énergie %': 100*(lag[okl].sum()-yy[okl].sum())/yy[okl].sum()})
    for k,(fs,m) in models.items():
        p = np.clip(m.predict(cols(new_X(w[ok]), fs)), 0, None)
        rows.append({'météo': wn, 'modèle': k, 'MAE': MAE(yy, p), 'MAE jour': MAE(yy[day], p[day]), 'énergie %': 100*(p.sum()-yy.sum())/yy.sum()})
pd.set_option('display.width', 200)
print(pd.DataFrame(rows).set_index(['météo','modèle']).round(3).to_string())
