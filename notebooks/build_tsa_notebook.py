"""Builds notebooks/02_time_series_analysis.ipynb from the ORIGINAL export data/BDD_to_Edam.xlsx.
Run:  ..\\.venv\\Scripts\\python build_tsa_notebook.py
      ..\\.venv\\Scripts\\python -m jupyter nbconvert --to notebook --execute --inplace 02_time_series_analysis.ipynb --ExecutePreprocessor.kernel_name=voltwise
"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# VoltWise : nettoyage de la base originale + analyse de séries temporelles (TSA)

Point de départ : l'export brut de l'onduleur et de la station météo, **`data/BDD_to_Edam.xlsx`**, sans aucune étape du premier notebook.
Le premier notebook (`model_training.ipynb`) partait d'un fichier déjà retouché (`BDDsfax.xlsx`) et traitait les données comme un tableau i.i.d.

Plan :
0. **Nettoyage de l'export brut** : timestamps, dates en français, `--`, pannes de l'onduleur
1. Régularité de l'index et profil des manquants
2. Imputation adaptée au temps des variables météo, comparée par une expérience de masquage
3. Décomposition STL
4. Stationnarité : ADF + KPSS
5. ACF / PACF
6. Features temporelles et validation `TimeSeriesSplit`
7. Modèle 1 (temps seul) vs Modèle 2 (+ météo), ancien vs nouveau
8. Diagnostic des résidus (Ljung-Box)
9. Le vrai test : avec la météo **prévue** (ce que reçoit l'application)
10. Une modification à la fois
11. Choix de la source météo
12. Choix du modèle : backtest mensuel
13. Pipeline final (v2) et conclusion
""")

code("""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
plt.rcParams['figure.figsize'] = (14, 4)

ROOT = Path.cwd() if (Path.cwd() / 'data').exists() else Path.cwd().parent
TARGET = 'Inverter1/Puissance DC totale(kW)'
IRR = 'Irradiation transitoire pente(W/㎡)'
TEMP, HUM, WIND = 'Température ambiante(℃)', 'Humidité ambiante(%RH)', 'Vitesse vent(m/s)'
WEATHER = [WIND, HUM, TEMP, IRR]

xl = pd.read_excel(ROOT / 'data' / 'BDD_to_Edam.xlsx')
print(xl.shape)
xl.head(3)
""")

md("""
## 0. Nettoyage de l'export brut

### 0.1 Un timestamp par variable
L'export contient **une colonne `Heure` par variable** (`Heure`, `Heure.1` … `Heure.9`).
Avant de fusionner sur un seul index, on vérifie qu'elles sont identiques ligne à ligne.
La colonne `Heure.9` (onduleur) mélange de vraies dates et du texte en français (`01/juil./2024 00:00`) : il faut la parser.
""")
code("""
MOIS = {'janv.':'01','févr.':'02','mars':'03','avr.':'04','mai':'05','juin':'06',
        'juil.':'07','août':'08','sept.':'09','oct.':'10','nov.':'11','déc.':'12'}
def parse_fr(v):
    if isinstance(v, str):
        d, m, rest = v.split('/', 2)
        return pd.to_datetime(f'{d}/{MOIS[m]}/{rest}', format='%d/%m/%Y %H:%M')
    return pd.Timestamp(v) if pd.notna(v) else pd.NaT

time_cols = [c for c in xl.columns if c.startswith('Heure')]
print('Types dans Heure.9 :', xl['Heure.9'].map(lambda v: type(v).__name__).value_counts().to_dict())
xl['Heure.9'] = xl['Heure.9'].map(parse_fr)
for c in time_cols[1:]:
    both = xl['Heure'].notna() & xl[c].notna()
    print(f'{c:8s} identique à Heure : {(xl.loc[both, c] == xl.loc[both, "Heure"]).mean():.0%}  ({both.sum()} lignes)')
print('Lignes sans timestamp principal (fin de fichier) :', xl['Heure'].isna().sum())
""")
code("""
value_cols = [c for c in xl.columns if not c.startswith('Heure')]
raw = xl.dropna(subset=['Heure']).set_index('Heure')[value_cols].sort_index()
dash = raw.apply(lambda s: s.astype(str).str.strip().eq('--'))
print('Valeurs "--" par colonne :'); print(dash.sum().to_string())
raw = raw.apply(pd.to_numeric, errors='coerce')
print('\\nPériode :', raw.index.min(), '→', raw.index.max(), '|', len(raw), 'heures')
""")

md("""
### 0.2 Que signifie `--` pour la production ?
La puissance DC contient **plus de 3 000 `--`**. Deux causes possibles :
- **la nuit** : l'onduleur est éteint, il n'enregistre rien → la vraie valeur est **0** ;
- **le jour** : l'enregistreur est en panne → la vraie valeur est **inconnue**.

On tranche avec l'irradiance, mesurée par un autre capteur.
""")
code("""
y_raw, irr_raw = raw[TARGET], raw[IRR]
ax = dash[TARGET].groupby(raw.index.hour).sum().plot.bar(color='tab:red', title='"--" de la puissance DC par heure')
ax.set_xlabel('heure'); plt.show()
for t in [5, 10, 20, 50]:
    low = y_raw[irr_raw < t].dropna()
    print(f'irradiance < {t:>2} W/m² : production max enregistrée = {low.max():.2f} kW ({len(low)} mesures)')
""")
md("""
Sous **10 W/m²** l'onduleur ne produit quasiment rien (≤ 0.11 kW) : un `--` y vaut 0.
Au-dessus, un `--` est une **panne d'enregistrement**. Où tombent ces pannes ?
""")
code("""
IRR_ON = 10
night_hours = [21, 22, 23, 0, 1, 2, 3, 4, 5]
is_dash = dash[TARGET]
no_sun = (irr_raw < IRR_ON) | (irr_raw.isna() & raw.index.hour.isin(night_hours))
outage = is_dash & ~no_sun

out_days = outage.groupby(raw.index.date).sum()
out_days = out_days[out_days >= 3]
print(len(out_days), 'jours avec panne en journée :')
print(pd.Series(pd.to_datetime(out_days.index).day_name(), index=out_days.index).value_counts().to_dict())
print('Irradiance moyenne pendant ces heures :', round(irr_raw[outage].mean()), 'W/m²')
out_days.to_frame('heures en panne').T
""")
md("""
**Constat :** les pannes tombent presque toutes le **samedi et le dimanche** (à partir de mi-octobre) et pendant
**toute la semaine du 16 au 23 décembre**. L'irradiance y est en moyenne de plusieurs centaines de W/m² : les panneaux produisaient,
c'est l'enregistrement qui manquait.

Conséquences :
- Les mettre à 0 (règle « `--` → 0 » du premier notebook) crée de faux labels : 0 kW en plein soleil.
- Dans le fichier `BDDsfax.xlsx` du premier notebook, ces heures avaient été **remplies à la main et par médiane saisonnière**
  (hiver, automne…). C'est raisonnable pour une variable explicative, mais pour la **cible** cela crée des labels synthétiques :
  le modèle apprend à reproduire la médiane, et l'évaluer sur ces heures surestime sa précision.
- Avec des pannes concentrées le week-end, une feature `day_name` peut apprendre « moins de production le week-end », ce qui n'a aucun sens physique.
- On **n'impute pas la cible** (ce serait inventer des labels) : ces heures sont marquées `NaN` et exclues de l'entraînement et de l'évaluation.
""")
code("""
target = y_raw.copy()
target[is_dash & no_sun] = 0.0
target[outage] = np.nan

old_path = ROOT / 'BDDsfax.xlsx'
if old_path.exists():   # comparaison avec le fichier retouché utilisé par le premier notebook
    old = pd.to_numeric(pd.read_excel(old_path).set_index('Heure')[TARGET].replace('--', np.nan), errors='coerce').reindex(raw.index)
    print('Heures en panne dans le fichier BDDsfax : mises à 0 :', int((old[outage] == 0).sum()),
          '| remplies (manuel / médiane saisonnière) :', int((old[outage] > 0).sum()),
          '| vides :', int(old[outage].isna().sum()))

df = raw[WEATHER].copy()
df[TARGET] = target
df = df.asfreq('h')
print('\\nCible : ', int(target.notna().sum()), 'heures valides,', int(outage.sum()), 'heures de panne exclues')
""")

md("## 1. Régularité de l'index et manquants météo")
code("""
print('Pas de temps observés :', df.index.to_series().diff().value_counts().to_dict())
print('Doublons :', df.index.duplicated().sum())

def gap_runs(s):
    m = s.isna(); grp = (m != m.shift()).cumsum()
    r = m.groupby(grp).agg(['sum', 'size']); return r[r['sum'] > 0]['size']

print('Longueur des trous (irradiance) :', gap_runs(df[IRR]).value_counts().sort_index().to_dict())
ax = df[IRR].isna().groupby(df.index.hour).sum().plot.bar(title='Irradiance manquante par heure', color='tab:red')
ax.set_xlabel('heure'); plt.show()
df[WEATHER].isna().sum()
""")
md("""
Les trous d'irradiance sont surtout des blocs **nocturnes** : le capteur ne remonte rien sans soleil, la vraie valeur est 0 W/m².
Une imputation par moyenne/médiane saisonnière (méthode du premier notebook) injecte une irradiance de jour en pleine nuit :
""")
code("""
season = pd.Series(df.index.month.map({12:'Winter',1:'Winter',2:'Winter',3:'Spring',4:'Spring',5:'Spring',
                                       6:'Summer',7:'Summer',8:'Summer',9:'Autumn',10:'Autumn',11:'Autumn'}), index=df.index)
night = df.index.hour.isin(night_hours)
fill = df[IRR].groupby(season).transform('mean')
print('Irradiance injectée la nuit par la méthode saisonnière (W/m²) :')
fill[df[IRR].isna() & night].groupby(season).first().round(1)
""")

md("""
## 2. Imputation adaptée au temps (variables météo)

Trois candidats comparés par une **expérience de masquage** : on cache 5 % de valeurs connues + 30 blocs de 6 h,
on impute, on mesure la MAE contre la vraie valeur.
- **Médiane saisonnière** (ancienne méthode, ignore l'ordre temporel)
- **Interpolation linéaire** dans le temps
- **Time-aware** : 0 la nuit pour l'irradiance, interpolation sur les trous ≤ 3 h, puis médiane de la même heure sur ±3 jours

On garde la meilleure méthode **par variable**.
""")
code("""
def impute_seasonal(s):
    return s.fillna(s.groupby(season).transform('median'))

def impute_linear(s):
    return s.interpolate('time').bfill().ffill()

def impute_time_aware(s, is_irr=False):
    s = s.copy()
    if is_irr:
        s[night & s.isna()] = 0.0
    s = s.interpolate('time', limit=3, limit_area='inside')
    same_hour = pd.concat([s.shift(24 * k) for k in (-3, -2, -1, 1, 2, 3)], axis=1).median(axis=1)
    return s.fillna(same_hour).interpolate('time').bfill().ffill()

rng = np.random.default_rng(42)
rows = []
for col in WEATHER:
    known = df[col].dropna().index
    hide = rng.choice(len(known), size=int(0.05 * len(known)), replace=False)
    starts = rng.choice(len(df) - 6, size=30, replace=False)
    block = pd.DatetimeIndex(np.unique(np.concatenate([df.index[s:s+6] for s in starts])))
    test_idx = known[hide].union(block.intersection(known))
    masked = df[col].copy(); masked[test_idx] = np.nan
    for name, f in [('Médiane saisonnière (ancien)', impute_seasonal),
                    ('Interpolation linéaire', impute_linear),
                    ('Time-aware', lambda s: impute_time_aware(s, col == IRR))]:
        rows.append({'variable': col, 'méthode': name,
                     'MAE': mean_absolute_error(df.loc[test_idx, col], f(masked)[test_idx])})
imp = pd.DataFrame(rows).pivot(index='variable', columns='méthode', values='MAE').round(2)
imp['meilleure'] = imp.idxmin(axis=1)
imp
""")
code("""
clean = df.copy()
for col in WEATHER:
    clean[col] = impute_time_aware(df[col], True) if col == IRR else impute_linear(df[col])
assert clean[WEATHER].isna().sum().sum() == 0
ax = clean.loc['2024-12-10':'2024-12-12', IRR].plot(label='time-aware', lw=2)
impute_seasonal(df[IRR]).loc['2024-12-10':'2024-12-12'].plot(ax=ax, label='médiane saisonnière', ls='--')
ax.set_title('Irradiance imputée : la méthode saisonnière crée du soleil la nuit'); ax.legend(); plt.show()
""")

md("""
## 3. Décomposition STL

STL et ACF demandent une série **continue**. La cible a des trous (pannes) à partir du 19 octobre :
l'analyse de structure se fait donc sur le **segment avant le premier jour de panne** (18 mai → 18 octobre, environ 5 mois),
où il ne manque que quelques heures isolées.
""")
code("""
first_outage_day = pd.Timestamp(out_days.index.min())      # premier jour avec ≥ 3 h de panne
seg = clean.loc[:first_outage_day - pd.Timedelta(hours=1), TARGET]
print('Segment continu :', seg.index.min(), '→', seg.index.max(), '|', len(seg), 'h | heures isolées manquantes :', seg.isna().sum())
seg = seg.interpolate('time')    # quelques heures isolées seulement, interpolées pour l'analyse de structure
stl = STL(seg, period=24, robust=True).fit()
fig = stl.plot(); fig.set_size_inches(14, 8); plt.show()
v = np.var
print(f'Force de la saisonnalité journalière : {max(0, 1 - v(stl.resid) / v(stl.resid + stl.seasonal)):.2f}'
      f' | force de la tendance : {max(0, 1 - v(stl.resid) / v(stl.resid + stl.trend)):.2f}')
""")
code("""
daily = clean[TARGET].resample('D').sum(min_count=24)   # NaN si une heure manque dans la journée
ax = daily.plot(marker='.', lw=.6, alpha=.6, label='énergie journalière (kWh), jours complets')
daily.rolling(14, min_periods=5, center=True).mean().plot(ax=ax, lw=2, label='moyenne mobile 14 j')
ax.set_title('Tendance saisonnière (trous = jours de panne)'); ax.legend(); plt.show()
""")

md("""
## 4. Stationnarité : ADF + KPSS

- **ADF** : H0 = racine unitaire (non stationnaire). p < 0.05 → stationnaire.
- **KPSS** : H0 = stationnaire. p < 0.05 → non stationnaire.
Les deux ont des hypothèses nulles opposées : s'ils sont d'accord, la conclusion est solide.
""")
code("""
def stationarity(s, name):
    s = s.dropna()
    adf_p = adfuller(s, autolag='AIC')[1]
    kpss_p = kpss(s, regression='c', nlags='auto')[1]
    if adf_p < .05 and kpss_p > .05: verdict = 'stationnaire'
    elif adf_p > .05 and kpss_p < .05: verdict = 'non stationnaire'
    else: verdict = 'mitigé'
    return {'série': name, 'ADF p': round(adf_p, 4), 'KPSS p': round(kpss_p, 4), 'verdict': verdict}

daily_seg = seg.resample('D').sum()
pd.DataFrame([
    stationarity(seg, 'production horaire'),
    stationarity(seg.diff(24), 'différence saisonnière (lag 24)'),
    stationarity(daily_seg, 'énergie journalière'),
    stationarity(daily_seg.diff(), 'énergie journalière différenciée'),
])
""")
md("""
La série horaire est dominée par un cycle journalier déterministe et une tendance saisonnière lente.
La différence `y(t) - y(t-24)` retire le cycle du soleil (ce que ferait un SARIMA avec D = 1, s = 24),
ce qui justifie les **lags 24 / 48** comme features.
""")

md("## 5. ACF / PACF")
code("""
fig, ax = plt.subplots(2, 1, figsize=(14, 7))
plot_acf(seg, lags=24 * 7, ax=ax[0], title='ACF production (7 jours)')
plot_pacf(seg, lags=72, ax=ax[1], method='ywm', title='PACF production (72 h)')
plt.tight_layout(); plt.show()
""")
md("""
- **ACF** : pics à 24, 48, 72 h… → saisonnalité journalière forte et persistante.
- **PACF** : forte au lag 1 (inertie heure par heure) et autour du lag 24 → lags utiles : t-1 (nowcast) et **t-24, t-48** (prévision J+1).
""")

md("""
## 6. Features temporelles et validation `TimeSeriesSplit`

- `day_name` retiré : le soleil ne connaît pas le jour de la semaine, et cette feature apprenait surtout les pannes du week-end.
- Heure encodée en **sin/cos** (23h et 0h sont voisines).
- Pas de *jour de l'année* : le test (oct. → janv.) sort de la plage vue à l'entraînement, un arbre n'extrapole pas.
- **Lags** de la cible : `y(t-24)`, `y(t-48)`, moyenne des 24 h de la veille (horizon J+1 respecté, pas de fuite).
- Heures de panne exclues de l'entraînement **et** du test.
- Validation **TimeSeriesSplit** : toujours entraîner sur le passé, valider sur le futur.
- Mêmes dates de test que le premier notebook : à partir du 15 octobre 2024.
""")
code("""
def make_features(f):
    X = pd.DataFrame(index=f.index)
    h = f.index.hour
    X['hour_sin'], X['hour_cos'] = np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24)
    for c in WEATHER: X[c] = f[c]
    X['lag_24'] = f[TARGET].shift(24)
    X['lag_48'] = f[TARGET].shift(48)
    X['roll24_lag24'] = f[TARGET].shift(24).rolling(24, min_periods=18).mean()
    X['irr_x_temp'] = f[IRR] * f[TEMP]   # le rendement PV baisse quand il fait chaud
    return X

X_all = make_features(clean)
ok = clean[TARGET].notna() & X_all.notna().all(axis=1)
X_all, y_all = X_all[ok], clean.loc[ok, TARGET]
split = pd.Timestamp('2024-10-15')
X_tr, X_te = X_all[X_all.index < split], X_all[X_all.index >= split]
y_tr, y_te = y_all[y_all.index < split], y_all[y_all.index >= split]
print('train', X_tr.shape, '| test', X_te.shape)
""")
code("""
grid = GridSearchCV(XGBRegressor(random_state=42),
                    {'n_estimators': [200, 400], 'learning_rate': [0.03, 0.08], 'max_depth': [3, 5],
                     'subsample': [0.8], 'colsample_bytree': [0.8]},
                    cv=TimeSeriesSplit(n_splits=5, gap=24), scoring='neg_mean_absolute_error', n_jobs=-1)
grid.fit(X_tr, y_tr)
tsa_model = grid.best_estimator_
print('Meilleurs paramètres :', grid.best_params_, '| MAE CV :', round(-grid.best_score_, 3))
""")

md("""
## 7. Modèle 1 (temps seul) vs Modèle 2 (+ météo), ancien vs nouveau

Le premier notebook comparait deux modèles : **Modèle 1** = variables de temps seules (jour + heure),
**Modèle 2** = temps + variables exogènes (météo). On garde cette structure et on refait les deux avec la logique TSA :

| | Ancien pipeline | Nouveau pipeline (TSA) |
|---|---|---|
| Modèle 1 | `day_name` + heure | heure sin/cos + lags 24 / 48 (équivalent d'un SARIMA) |
| Modèle 2 | Modèle 1 + météo imputée par médiane saisonnière | Modèle 1 + météo imputée time-aware (équivalent d'un SARIMAX) |

Ancien pipeline entraîné avec la règle du premier notebook (`--` → 0, donc pannes à 0). Tous évalués sur les **mêmes heures de test valides**,
avec la **météo mesurée** par la station (cas idéal). Skill = 1 − MAE / MAE de la persistance J-1.
""")
code("""
old_df = df.copy()
for c in WEATHER: old_df[c] = impute_seasonal(df[c])
old_df[TARGET] = old_df[TARGET].fillna(0)            # pannes mises à 0, comme avant
Xo1 = pd.DataFrame({'hour': old_df.index.hour}, index=old_df.index).join(
    pd.get_dummies(pd.Series(old_df.index.day_name(), index=old_df.index), prefix='day', dtype=int))
Xo2 = Xo1.copy()
for c in WEATHER: Xo2[c] = old_df[c]
tr_o = Xo1.index < split
P_OLD = dict(random_state=42, learning_rate=0.05, max_depth=5, n_estimators=100)
old_m1 = XGBRegressor(**P_OLD).fit(Xo1[tr_o], old_df.loc[tr_o, TARGET])
old_m2 = XGBRegressor(**P_OLD).fit(Xo2[tr_o], old_df.loc[tr_o, TARGET])

ts_cols = ['hour_sin', 'hour_cos', 'lag_24', 'lag_48', 'roll24_lag24']
new_m1 = XGBRegressor(**grid.best_params_, random_state=42).fit(X_tr[ts_cols], y_tr)

preds = pd.DataFrame({'réel': y_te,
                      'persistance J-1': X_te['lag_24'],
                      'M1 ancien (jour + heure)': old_m1.predict(Xo1.loc[X_te.index]),
                      'M1 nouveau (heure sin/cos + lags)': np.clip(new_m1.predict(X_te[ts_cols]), 0, None),
                      'M2 ancien (+ météo)': old_m2.predict(Xo2.loc[X_te.index]),
                      'M2 nouveau (+ météo, TSA)': np.clip(tsa_model.predict(X_te), 0, None)}, index=X_te.index)
MODELS7 = [c for c in preds.columns if c != 'réel']

def scores(p, models):
    base = mean_absolute_error(p['réel'], p['persistance J-1'])
    return pd.DataFrame([{'modèle': m, 'MAE': mean_absolute_error(p['réel'], p[m]),
                          'RMSE': np.sqrt(mean_squared_error(p['réel'], p[m])), 'R²': r2_score(p['réel'], p[m]),
                          'skill vs persistance': 1 - mean_absolute_error(p['réel'], p[m]) / base}
                         for m in models]).set_index('modèle').round(3)

daytime = ~preds.index.hour.isin(night_hours)
print('Toutes heures valides'); display(scores(preds, MODELS7))
print('Heures de jour uniquement'); display(scores(preds[daytime], MODELS7))
""")
md("""
**Lecture :**
- **Modèle 1** : la logique TSA divise l'erreur par ~1.5 (les lags disent au modèle s'il faisait beau hier, `day_name` ne connaît que la journée moyenne).
  Il reste moins bon que la persistance J-1 : entraîné sur mai → oct., testé oct. → janv., un arbre n'extrapole pas vers l'hiver.
- **Modèle 2** : la météo écrase tout le reste. Les deux pipelines sont proches, le nouveau légèrement meilleur.
- La conclusion du premier notebook (**les variables exogènes sont indispensables**) est confirmée.
""")
code("""
ax = preds.loc['2024-11-04':'2024-11-08', ['réel', 'M2 ancien (+ météo)', 'M2 nouveau (+ météo, TSA)']].plot(figsize=(14, 5), style=['k-', '--', '-'])
ax.set_title('Test : une semaine de novembre (le week-end en panne est exclu)'); ax.set_ylabel('kW'); plt.show()
pd.Series(tsa_model.feature_importances_, index=X_tr.columns).sort_values().plot.barh(
    title='Importance des features (Modèle 2 TSA)', figsize=(8, 5)); plt.show()
""")
md("""
L'irradiance porte l'essentiel de l'importance, puis irradiance × température et l'heure. Les lags pèsent très peu
**quand l'irradiance de l'heure est connue** : le choix métier des variables du premier notebook était le bon.
""")

md("""
## 8. Diagnostic des résidus

Un bon modèle laisse un **bruit blanc**. Test de **Ljung-Box** (H0 = pas d'autocorrélation jusqu'au lag k),
calculé sur une série horaire régulière (les heures de panne restent vides).
""")
code("""
resid = (preds['réel'] - preds['M2 nouveau (+ météo, TSA)']).asfreq('h')
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
resid.plot(ax=ax[0], title='Résidus (test)', lw=.6)
plot_acf(resid.dropna(), lags=72, ax=ax[1], title='ACF des résidus')
plt.show()
acorr_ljungbox(resid.dropna(), lags=[1, 24, 48], return_df=True).round(4)
""")
md("Les résidus restent autocorrélés : nuages persistants, erreurs qui durent plusieurs heures. Il reste du signal temporel non exploité.")

md("""
## 9. Le vrai test : avec la météo **prévue**

Jusqu'ici le modèle recevait la météo **mesurée** : c'est connaître le temps parfaitement à l'avance.
L'application, elle, reçoit des **prévisions** Open-Meteo. On récupère les prévisions archivées pour Sfax sur toute la période
(ce que l'app aurait vu à l'époque) et on refait les tests avec.

Deux détails :
- Open-Meteo date une heure par sa **fin** (valeur à 11h = 10h → 11h), la station par son **début** : on décale la prévision d'une heure.
- Les lags ne sont pas utilisables dans l'app (pas d'accès à l'onduleur), donc on compare des modèles **sans lags**.
""")
code("""
import json, ssl, urllib.request, urllib.parse, certifi, joblib
CACHE = ROOT / 'experiments' / 'cache'; CACHE.mkdir(parents=True, exist_ok=True)
FMODELS = ['ecmwf_ifs025', 'gfs_seamless', 'icon_seamless', 'meteofrance_seamless']
FVARS = ['global_tilted_irradiance', 'temperature_2m', 'relative_humidity_2m', 'wind_speed_10m']
cache = CACHE / 'forecast_full.json'
if cache.exists():
    full = json.loads(cache.read_text())
else:
    params = dict(latitude=34.74, longitude=10.76, start_date=clean.index.min().strftime('%Y-%m-%d'),
                  end_date=clean.index.max().strftime('%Y-%m-%d'), timezone='Africa/Tunis', wind_speed_unit='ms',
                  tilt=30, azimuth=0, hourly=','.join(FVARS + ['cloud_cover']), models=','.join(FMODELS))
    url = 'https://historical-forecast-api.open-meteo.com/v1/forecast?' + urllib.parse.urlencode(params)
    ctx = ssl.create_default_context(cafile=certifi.where())
    full = json.load(urllib.request.urlopen(url, context=ctx, timeout=120))
    cache.write_text(json.dumps(full))
hf = full['hourly']; tf = pd.to_datetime(hf['time'])

def forecast(models, shift=True):
    f = pd.DataFrame(index=tf)
    for var, name in zip(FVARS, [IRR, TEMP, HUM, WIND]):
        f[name] = pd.DataFrame({m: hf[f'{var}_{m}'] for m in models}, index=tf).astype(float).mean(axis=1)
    if shift: f = f.shift(-1, freq='h')
    return f.reindex(clean.index).interpolate(limit=3)

meas = df[IRR]   # irradiance mesurée, non imputée
print('Corrélation irradiance mesurée / prévue : sans décalage',
      round(meas.corr(forecast(FMODELS, shift=False)[IRR]), 3), '| décalée d\\'une heure', round(meas.corr(forecast(FMODELS)[IRR]), 3))
""")
code("""
fc_app = forecast(FMODELS)                       # ce que l'app v1 utilisait : moyenne des 4 modèles
te = (clean.index >= split) & clean[TARGET].notna() & fc_app.notna().all(axis=1)
y_fc = clean.loc[te, TARGET]; day_fc = ~y_fc.index.hour.isin(night_hours)

def old_feats(w):
    X = pd.DataFrame({'hour': w.index.hour}, index=w.index)
    for c in WEATHER: X[c] = w[c]
    for d in ['Friday', 'Monday', 'Saturday', 'Sunday', 'Thursday', 'Tuesday', 'Wednesday']:
        X[f'day_{d}'] = (w.index.day_name() == d).astype(int)
    return X

def new_feats(w):
    X = pd.DataFrame(index=w.index)
    X['hour_sin'], X['hour_cos'] = np.sin(2*np.pi*w.index.hour/24), np.cos(2*np.pi*w.index.hour/24)
    for c in WEATHER: X[c] = w[c]
    X['irr_x_temp'] = w[IRR] * w[TEMP]
    return X

# 1) le modèle sauvegardé que l'app v1 chargeait
pkl = joblib.load(ROOT / 'experiments' / 'legacy' / 'best_model_exogenous.pkl')
cols_pkl = pkl.get_booster().feature_names
raw_night = pkl.predict(old_feats(fc_app[te])[cols_pkl])[~day_fc]
print(f'.pkl de l\\'app v1, prédiction brute la nuit : moyenne {raw_night.mean():.2f} kW (devrait être 0)')

# 2) l'ancien pipeline ré-entraîné correctement : labels du fichier BDDsfax, météo médiane saisonnière
bdd = pd.read_excel(ROOT / 'BDDsfax.xlsx').replace('--', np.nan).set_index('Heure').apply(pd.to_numeric, errors='coerce')
bdd = bdd.loc[:split - pd.Timedelta(hours=1)]
sb = bdd.index.month.map({12:'W',1:'W',2:'W',3:'Sp',4:'Sp',5:'Sp',6:'Su',7:'Su',8:'Su',9:'A',10:'A',11:'A'})
for c in WEATHER: bdd[c] = bdd[c].fillna(bdd[c].groupby(sb).transform('median'))
old_re = XGBRegressor(random_state=42, learning_rate=0.05, max_depth=3, n_estimators=200).fit(old_feats(bdd[WEATHER])[cols_pkl], bdd[TARGET].fillna(0))

# 3) le nouveau pipeline sans lags, entraîné sur la station
tr_ok = (clean.index < split) & clean[TARGET].notna()
new_nl = XGBRegressor(random_state=42, learning_rate=0.05, max_depth=3, n_estimators=200).fit(new_feats(clean.loc[tr_ok, WEATHER]), clean.loc[tr_ok, TARGET])

def sc(p, y=y_fc, d=day_fc):
    p = np.clip(np.asarray(p, float), 0, None)
    return {'MAE': mean_absolute_error(y, p), 'MAE jour': mean_absolute_error(y[d], p[d]),
            'énergie %': 100 * (p.sum() - y.sum()) / y.sum()}

pd.DataFrame({'.pkl de l\\'app v1 (tel quel)': sc(pkl.predict(old_feats(fc_app[te])[cols_pkl])),
              'ancien pipeline ré-entraîné': sc(old_re.predict(old_feats(fc_app[te])[cols_pkl])),
              'nouveau pipeline sans lags': sc(new_nl.predict(new_feats(fc_app[te])))}).T.round(3)
""")
md("""
**Lecture :**
- Le fichier `.pkl` que l'app chargeait est **cassé** : sauvegardé avec une autre version d'XGBoost, il a perdu sa valeur de départ.
  Il prédit une puissance négative la nuit (masquée par un `max(0, …)` dans l'app) et **sous-estime l'énergie d'environ 30 %**.
- Ré-entraînés correctement, ancien et nouveau pipeline sont **à égalité** avec la météo prévue : l'écart est de l'ordre du bruit.
- Avec la météo mesurée l'erreur était ~0.09 kW, avec la prévision ~0.16 kW : **la qualité de la prévision météo est le vrai goulot**.
""")

md("""
## 10. Une modification à la fois

Pour savoir ce que chaque étape apporte, on part de l'ancien pipeline et on ajoute les changements un par un,
avec les **mêmes réglages d'arbre** (200 arbres, profondeur 3), évalué avec la météo prévue et avec la météo mesurée.
""")
code("""
meas_te = clean[WEATHER]
old_w_clean_tr = old_df.loc[tr_ok, WEATHER]     # météo médiane saisonnière, heures de cible valides
steps = [
    ('1 ancien : labels BDDsfax + météo médiane + jour/heure', old_feats, old_feats(bdd[WEATHER]), bdd[TARGET].fillna(0)),
    ('2 + labels propres (pannes exclues)', old_feats, old_feats(old_w_clean_tr), clean.loc[tr_ok, TARGET]),
    ('3 + météo imputée time-aware', old_feats, old_feats(clean.loc[tr_ok, WEATHER]), clean.loc[tr_ok, TARGET]),
    ('4 + heure sin/cos, irr × temp, sans jour', new_feats, new_feats(clean.loc[tr_ok, WEATHER]), clean.loc[tr_ok, TARGET]),
]
rows = []
for name, feat, Xs, ys in steps:
    m = XGBRegressor(random_state=42, learning_rate=0.05, max_depth=3, n_estimators=200).fit(Xs[[c for c in Xs.columns]], ys)
    cols = list(Xs.columns)
    rows.append({'étape': name,
                 'MAE prévision': sc(m.predict(feat(fc_app[te])[cols]))['MAE'],
                 'MAE mesurée': sc(m.predict(feat(meas_te[te])[cols]))['MAE']})
pd.DataFrame(rows).set_index('étape').round(3)
""")
md("""
Les écarts entre étapes sont petits (~0.01 kW). Avec la météo mesurée, les **labels propres** aident le plus.
Avec la météo prévue, tout se vaut : l'erreur de prévision domine. Les étapes 2 à 4 rendent surtout le pipeline **juste**
(pas de faux labels, pas de soleil la nuit, pas de variable sans sens physique), sans gain de précision visible.
""")

md("""
## 11. Quelle source météo ?

On compare chaque modèle météo d'Open-Meteo à l'irradiance mesurée par la station (heures de jour, période de test),
puis l'erreur sur la puissance avec le modèle le plus simple, `P = k × irradiance` (k appris sur la station).
""")
code("""
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
k_lin = LinearRegression(fit_intercept=False).fit(clean.loc[tr_ok, [IRR]], clean.loc[tr_ok, TARGET])
sources = {m.split('_')[0].upper(): [m] for m in FMODELS}
sources['MOYENNE 4 (app v1)'] = FMODELS
sources['ECMWF + MÉTÉO-FRANCE (choisi)'] = ['ecmwf_ifs025', 'meteofrance_seamless']
rows = []
for name, ms in sources.items():
    f = forecast(ms)
    okd = (clean.index >= split) & ~clean.index.hour.isin(night_hours) & meas.notna() & f[IRR].notna()
    err = f.loc[okd, IRR] - meas[okd]
    rows.append({'source': name, 'MAE irradiance (W/m²)': err.abs().mean(), 'biais (W/m²)': err.mean(),
                 **{k: v for k, v in sc(k_lin.predict(f.loc[te, [IRR]])).items()}})
pd.DataFrame(rows).set_index('source').round(3)
""")
md("""
- **GFS** surestime le soleil d'environ 60 W/m² et tire la moyenne des 4 vers le haut.
- La moyenne **ECMWF + Météo-France** a la plus faible erreur d'irradiance et une énergie totale quasi exacte : c'est la source retenue.
- Une correction de biais (MOS) apprise sur l'été a été testée (`experiments/weather_test.py`) : elle dégrade l'hiver, donc elle n'est pas utilisée.
""")

md("""
## 12. Quel modèle ? Backtest mensuel

Un seul découpage train/test peut tromper. On fait un **backtest glissant** : pour chaque mois d'août à janvier,
on entraîne sur tout ce qui précède et on teste sur ce mois, avec la météo prévue ECMWF + Météo-France.
Nouveau candidat : un modèle **appris directement sur la météo prévue** (il reçoit pendant l'entraînement le même type d'entrée que dans l'app).
""")
code("""
fc_best = forecast(['ecmwf_ifs025', 'meteofrance_seamless'])
yall = clean[TARGET]
cands = {
    'P = k × irradiance':            (lambda w: w[[IRR]], lambda: LinearRegression(fit_intercept=False), 'station'),
    'XGBoost petit':                 (new_feats, lambda: XGBRegressor(random_state=42, learning_rate=0.05, max_depth=3, n_estimators=200), 'station'),
    'Random Forest':                 (new_feats, lambda: RandomForestRegressor(300, min_samples_leaf=5, random_state=42, n_jobs=-1), 'station'),
    'Random Forest appris sur prévision': (new_feats, lambda: RandomForestRegressor(300, min_samples_leaf=5, random_state=42, n_jobs=-1), 'forecast'),
}
rows = []
for month in pd.period_range('2024-08', '2025-01', freq='M'):
    trm = (clean.index < month.start_time) & yall.notna()
    tem = (clean.index >= month.start_time) & (clean.index <= month.end_time) & yall.notna() & fc_best.notna().all(axis=1)
    for name, (feat, make, src) in cands.items():
        W = clean[WEATHER] if src == 'station' else fc_best
        ok = trm & W.notna().all(axis=1)
        m = make().fit(feat(W[ok]), yall[ok])
        p = np.clip(m.predict(feat(fc_best[tem])), 0, None)
        rows.append({'mois': str(month), 'modèle': name, 'MAE': mean_absolute_error(yall[tem], p)})
bt = pd.DataFrame(rows).pivot(index='modèle', columns='mois', values='MAE')
bt['moyenne'] = bt.mean(axis=1)
bt = bt.sort_values('moyenne')
display(bt.round(3))
ax = bt.drop(columns='moyenne').T.plot(marker='o', figsize=(12, 4), title='MAE par mois (météo prévue ECMWF + Météo-France)')
ax.set_ylabel('kW'); plt.show()
""")
md("""
Le **Random Forest appris sur la météo prévue** est le meilleur **chaque mois**, environ 12 % d'erreur en moins que les autres,
qui sont entre eux à égalité (XGBoost, Random Forest station, `k × irradiance`). En apprenant sur des prévisions,
il apprend à vivre avec leurs erreurs. Le gain n'apparaissait pas sur un seul découpage : d'où l'intérêt du backtest.
""")

md("""
## 13. Pipeline final (v2) et conclusion

**Ce que l'application utilise maintenant** (`train_final_model.py`, `models/`) :
1. **Données** : export brut, `--` → 0 sans soleil, pannes exclues (pas d'imputation de la cible).
2. **Météo** : prévision Open-Meteo, moyenne **ECMWF + Météo-France**, décalée d'une heure pour s'aligner sur la station.
3. **Modèle** : **Random Forest appris sur la météo prévue**, features = heure sin/cos, vent, humidité, température, irradiance, irradiance × température.
4. **Secours** : `P = k × irradiance` (k ≈ 0.00405 kW par W/m²) si le modèle ne se charge pas. Sous 10 W/m², la prédiction vaut 0.

**Ce que l'analyse a appris :**
- Le choix métier des variables (heure + météo) était juste : l'irradiance explique l'essentiel, les variables de jour n'ont pas de sens.
- La TSA (STL, ADF/KPSS, ACF) explique la structure (cycle journalier très fort, d'où les lags 24 / 48) et améliore beaucoup
  un modèle **sans météo**, mais apporte peu quand l'irradiance est connue.
- Les vrais gains viennent de : un **modèle sauvegardé qui fonctionne**, une **meilleure source météo**, un modèle **appris sur des prévisions**,
  et une évaluation honnête (labels réels, validation dans l'ordre du temps, baseline de persistance, backtest mensuel).

**Limites :** ~8 mois de données (pas de cycle annuel complet, août/septembre sous-estimés quand le modèle n'a vu que l'été naissant),
résidus encore autocorrélés, erreur dominée par la prévision météo.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'voltwise', 'display_name': 'VoltWise (.venv)', 'language': 'python'}})
out = Path(__file__).with_name('02_time_series_analysis.ipynb')
nbf.write(nb, out)
print('written', out)
