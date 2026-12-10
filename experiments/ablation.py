"""One change at a time, from the old pipeline to the new one, with fixed tree settings."""
from common import *
w = wx['Prévision app (moyenne 4 modèles)']; wm = wx['Météo mesurée (station, idéal)']
y = clean.loc[split:end, TARGET]
ok = y.notna() & w.notna().all(axis=1); yy = y[ok]; day = ~yy.index.hour.isin(night_hours)
clean_tr = clean.loc[:split - pd.Timedelta(hours=1)]; clean_tr = clean_tr[clean_tr[TARGET].notna()]
# clean labels but old seasonal weather imputation
sw = g['impute_seasonal']
oldw = g['df'].copy()
for c in WEATHER: oldw[c] = sw(g['df'][c])
oldw_tr = oldw.loc[clean_tr.index]
def run(name, Xf, Xtr, ytr, params):
    m = XGBRegressor(random_state=42, **params).fit(Xtr, ytr)
    out = {}
    for wn, ww in [('prévision', w), ('mesurée', wm)]:
        p = np.clip(m.predict(Xf(ww[ok])), 0, None); out[f'MAE {wn}'] = MAE(yy, p); out[f'MAE jour {wn}'] = MAE(yy[day], p[day])
    return {'étape': name, **out}
for pname, P in [('petit arbre (200, prof. 3, lr .05)', dict(learning_rate=0.05, max_depth=3, n_estimators=200)),
                 ('grand arbre (400, prof. 5, lr .03)', dict(learning_rate=0.03, max_depth=5, n_estimators=400, subsample=.8, colsample_bytree=.8))]:
    rows = [run('1 ancien : labels BDDsfax + météo médiane + jour/heure', old_X, old_X(bdd[WEATHER]), bdd[TARGET], P),
            run('2 + labels propres (pannes exclues)', old_X, old_X(oldw_tr[WEATHER]), clean_tr[TARGET], P),
            run('3 + météo imputée time-aware', old_X, old_X(clean_tr[WEATHER]), clean_tr[TARGET], P),
            run('4 + heure sin/cos, irr×temp, sans jour (nouveau)', new_X, new_X(clean_tr[WEATHER]), clean_tr[TARGET], P),
            run('5 nouveau sans irr×temp', lambda f: new_X(f).drop(columns='irr_x_temp'), new_X(clean_tr[WEATHER]).drop(columns='irr_x_temp'), clean_tr[TARGET], P)]
    print('\n==', pname); print(pd.DataFrame(rows).set_index('étape').round(3).to_string())
