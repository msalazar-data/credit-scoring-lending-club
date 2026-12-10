"""Genera notebooks/02_scorecard.ipynb (ejecutar después con nbconvert)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# 02 · Scorecard WoE + regresión logística\n\n"
       "Modelo de PD estilo banca: binning óptimo monotónico → WoE → selección de variables → "
       "logística → escalamiento a puntos (PDO). Validado en test (mismas cosechas) y "
       "out-of-time (2015) contra el benchmark de Lending Club (`sub_grade`).\n\n"
       "**Muestra:** créditos de 36 meses maduros · desarrollo 2013–2014 (70/30) · OOT 2015."),
    code("import sys, warnings; sys.path.insert(0, '..'); warnings.filterwarnings('ignore')\n"
         "import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib\n"
         "from optbinning import BinningProcess, Scorecard\n"
         "from sklearn.linear_model import LogisticRegression\n"
         "from src.sample import load_splits, candidate_features, gini, ks, psi\n"
         "sns.set_theme(style='whitegrid'); FIG = '../reports/figures/'\n"
         "train, test, oot = load_splits()\n"
         "feats = candidate_features(train)\n"
         "pd.DataFrame({s: [len(d), d.target.mean()] for s, d in [('train', train), ('test', test), ('oot', oot)]},\n"
         "             index=['n', 'bad_rate']).round(4)"),
    md("## 1. Binning óptimo y filtro por IV\n\n"
       "Tendencia monotónica (ascendente o descendente) en numéricas para que los puntos tengan "
       "sentido de negocio; bins con ≥5% de la población. Se descartan variables con IV < 0.02."),
    code("cat = [c for c in feats if not pd.api.types.is_numeric_dtype(train[c])]\n"
         "params = {c: {'monotonic_trend': 'auto_asc_desc'} for c in feats if c not in cat}\n"
         "bp = BinningProcess(feats, categorical_variables=cat, min_bin_size=0.05, max_n_bins=8,\n"
         "                    binning_fit_params=params, selection_criteria={'iv': {'min': 0.02}})\n"
         "bp.fit(train[feats], train.target)\n"
         "summ = bp.summary().sort_values('iv', ascending=False)\n"
         "summ[['name', 'dtype', 'n_bins', 'iv', 'selected']].head(30)"),
    md("## 2. Filtro de correlación\n\n"
       "Entre variables WoE con |ρ| > 0.6 se conserva la de mayor IV (evita coeficientes inestables)."),
    code("sel = summ[summ.selected].name.tolist()  # ya ordenadas por IV\n"
         "W = bp.transform(train[feats], metric='woe')[sel]\n"
         "corr = W.corr().abs(); keep = []\n"
         "for v in sel:\n"
         "    if all(corr.loc[v, k] <= 0.6 for k in keep): keep.append(v)\n"
         "print(len(sel), '->', len(keep)); keep"),
    md("## 3. Selección forward por Gini en test\n\n"
       "Se agrega la variable que más sube el Gini de test; se para cuando la ganancia es < 0.002. "
       "Resultado: un scorecard parsimonioso, fácil de explicar a comité de crédito."),
    code("Wte = bp.transform(test[feats], metric='woe')\n"
         "def fit_gini(vs):\n"
         "    m = LogisticRegression(max_iter=1000).fit(W[vs], train.target)\n"
         "    return gini(test.target, m.predict_proba(Wte[vs])[:, 1]), m\n"
         "chosen, path, best = [], [], 0\n"
         "while True:\n"
         "    rest = [v for v in keep if v not in chosen]\n"
         "    if not rest: break\n"
         "    g, v = max((fit_gini(chosen + [v])[0], v) for v in rest)\n"
         "    if g - best < 0.002: break\n"
         "    chosen.append(v); best = g; path.append((v, round(g, 4)))\n"
         "pd.DataFrame(path, columns=['variable agregada', 'Gini test'])"),
    code("# Chequeo de signos: con WoE todos los coeficientes deben tener el mismo signo.\n"
         "_, m = fit_gini(chosen)\n"
         "coef = pd.Series(m.coef_[0], chosen).round(3); print(coef)\n"
         "assert (np.sign(coef) == np.sign(coef.iloc[0])).all(), 'signo invertido: revisar colinealidad'"),
    md("## 4. Scorecard final y escalamiento a puntos\n\n"
       "Convención: **600 puntos = odds 50:1 (bueno:malo), PDO = 20** (cada 20 puntos se duplican "
       "las odds). Mayor score = menor riesgo."),
    code("bp_final = BinningProcess(chosen, categorical_variables=[c for c in chosen if c in cat],\n"
         "                          min_bin_size=0.05, max_n_bins=8,\n"
         "                          binning_fit_params={c: params[c] for c in chosen if c in params})\n"
         "sc = Scorecard(binning_process=bp_final, estimator=LogisticRegression(max_iter=1000),\n"
         "               scaling_method='pdo_odds',\n"
         "               scaling_method_params={'pdo': 20, 'odds': 50, 'scorecard_points': 600},\n"
         "               rounding=True)\n"
         "sc.fit(train[chosen], train.target)\n"
         "table = sc.table(style='detailed')\n"
         "table.to_csv('../reports/scorecard_table.csv', index=False)\n"
         "joblib.dump(sc, '../models/scorecard.joblib')\n"
         "table[['Variable', 'Bin', 'Count (%)', 'Event rate', 'WoE', 'Points']]"),
    md("## 5. Validación: discriminación\n\n"
       "Comparamos contra `sub_grade` de Lending Club, que **sí usa información que no tenemos** "
       "(su propio modelo, más datos del solicitante)."),
    code("sets = {'train': train, 'test': test, 'oot': oot}\n"
         "scores = {k: sc.score(d[chosen]) for k, d in sets.items()}\n"
         "pd_ = {k: sc.predict_proba(d[chosen])[:, 1] for k, d in sets.items()}\n"
         "rows = []\n"
         "for k, d in sets.items():\n"
         "    sg = d.sub_grade.astype('category').cat.codes\n"
         "    rows.append({'muestra': k, 'n': len(d), 'bad_rate': d.target.mean(),\n"
         "                 'Gini scorecard': gini(d.target, pd_[k]), 'KS scorecard': ks(d.target, pd_[k]),\n"
         "                 'Gini LC sub_grade': gini(d.target, sg), 'KS LC sub_grade': ks(d.target, sg)})\n"
         "res = pd.DataFrame(rows).set_index('muestra').round(3)\n"
         "res.to_csv('../reports/scorecard_metrics.csv'); res"),
    code("from sklearn.metrics import roc_curve\n"
         "fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))\n"
         "for k in ['test', 'oot']:\n"
         "    f, t, _ = roc_curve(sets[k].target, pd_[k]); ax[0].plot(f, t, label=f'scorecard {k}')\n"
         "f, t, _ = roc_curve(oot.target, oot.sub_grade.astype('category').cat.codes)\n"
         "ax[0].plot(f, t, '--', label='LC sub_grade oot'); ax[0].plot([0, 1], [0, 1], 'k:', lw=.8)\n"
         "ax[0].set(title='ROC', xlabel='FPR', ylabel='TPR'); ax[0].legend()\n"
         "for y, lab in [(0, 'buenos'), (1, 'malos')]:\n"
         "    sns.kdeplot(scores['oot'][oot.target == y], ax=ax[1], label=lab, fill=True, alpha=.3)\n"
         "ax[1].set(title='Distribución de score — OOT 2015', xlabel='score'); ax[1].legend()\n"
         "plt.tight_layout(); plt.savefig(FIG + 'scorecard_roc_dist.png', dpi=120); plt.show()"),
    md("## 6. Estabilidad: PSI del score y CSI por variable\n\n"
       "PSI < 0.1 estable · 0.1–0.25 vigilar · > 0.25 cambio relevante."),
    code("print('PSI score train→test:', round(psi(scores['train'], scores['test']), 4))\n"
         "print('PSI score train→oot :', round(psi(scores['train'], scores['oot']), 4))\n"
         "bpf = sc.binning_process_\n"
         "Wtr, Woot = bpf.transform(train[chosen], metric='woe'), bpf.transform(oot[chosen], metric='woe')\n"
         "def csi(a, b):\n"
         "    pa, pb = a.value_counts(normalize=True), b.value_counts(normalize=True)\n"
         "    pa, pb = pa.align(pb, fill_value=1e-6)\n"
         "    return float(((pb - pa) * np.log(pb / pa)).sum())\n"
         "pd.Series({c: csi(Wtr[c], Woot[c]) for c in chosen}, name='CSI train→oot').sort_values(ascending=False).round(4)"),
    md("## 7. Calibración y bandas de score (OOT)\n\n"
       "El target sube de 13.2% (desarrollo) a 14.9% (2015): esperamos que la PD **subestime** "
       "un poco en OOT; en producción se recalibraría el intercepto sin tocar el ranking."),
    code("b = pd.DataFrame({'score': scores['oot'], 'pd': pd_['oot'], 'y': oot.target})\n"
         "b['banda'] = pd.qcut(b.score, 10, duplicates='drop')\n"
         "bands = b.groupby('banda', observed=True).agg(n=('y', 'size'), score_min=('score', 'min'),\n"
         "    score_max=('score', 'max'), pd_media=('pd', 'mean'), bad_rate_real=('y', 'mean'))\n"
         "bands['pct'] = bands.n / bands.n.sum()\n"
         "bands.to_csv('../reports/scorecard_bands_oot.csv'); bands.round(3)"),
    code("ax = bands.plot(x='score_min', y=['pd_media', 'bad_rate_real'], marker='o', figsize=(7, 4))\n"
         "ax.set(title='Calibración por decil — OOT 2015', xlabel='score (mín. de la banda)', ylabel='tasa de default')\n"
         "plt.tight_layout(); plt.savefig(FIG + 'scorecard_calibration_oot.png', dpi=120); plt.show()"),
]
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
p = Path(__file__).resolve().parents[1] / "notebooks" / "02_scorecard.ipynb"
nbf.write(nb, p)
print(p)
