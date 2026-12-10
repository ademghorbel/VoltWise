"""Old app model (.pkl) vs old pipeline retrained vs new no-lag model, fed with FORECAST weather,
scored on the real inverter power, Oct 15 2024 to Jan 16 2025."""
from common import *

# ---- 4. score on valid test hours ----
y = clean.loc[split:end, TARGET]
rows, preds = [], {}
for wname, w in wx.items():
    ok = y.notna() & w.notna().all(axis=1)
    yy = y[ok]; day = ~yy.index.hour.isin(night_hours)
    for mname, p in [('ANCIEN .pkl tel que l\'app le lance', np.clip(old_model.predict(old_X(w[ok])), 0, None)),
                     ('ANCIEN pipeline ré-entraîné', np.clip(old_retrained.predict(old_X(w[ok])), 0, None)),
                     ('NOUVEAU (sans lags)', np.clip(new_model.predict(new_X(w[ok])), 0, None))]:
        preds[(wname, mname)] = pd.Series(p, index=yy.index)
        rows.append({'météo': wname, 'modèle': mname, 'heures': len(yy),
                     'MAE': MAE(yy, p), 'RMSE': np.sqrt(MSE(yy, p)), 'R²': R2(yy, p),
                     'MAE jour': MAE(yy[day], p[day]),
                     'erreur énergie totale %': 100 * (p.sum() - yy.sum()) / yy.sum()})
res = pd.DataFrame(rows).set_index(['météo', 'modèle']).round(3)
pd.set_option('display.width', 200)
print(res.to_string())
res.to_csv(OUT / 'live_test_results.csv', encoding='utf-8-sig')

# per month, app forecast
w = 'Prévision app (moyenne 4 modèles)'
m = pd.DataFrame({k[1]: (preds[k] - y.reindex(preds[k].index)).abs() for k in preds if k[0] == w})
print('\nMAE par mois (prévision app):'); print(m.groupby(m.index.to_period('M')).mean().round(3).to_string())

# one week plot
wk = slice('2024-11-04', '2024-11-08')
ax = y.loc[wk].plot(color='k', lw=2, label='réel', figsize=(14, 5))
for k in preds:
    if k[0] == w: preds[k].loc[wk].plot(ax=ax, label=k[1])
ax.set_title('Prévision météo de l\'app → puissance prédite vs réelle'); ax.legend(); plt.savefig(OUT / 'live_test_week.png', dpi=110, bbox_inches='tight')
print('\nsaved', OUT / 'live_test_results.csv', OUT / 'live_test_week.png')
