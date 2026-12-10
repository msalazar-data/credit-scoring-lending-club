"""Genera notebooks/01_eda.ipynb (ejecutar después con nbconvert)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# 01 · EDA — Lending Club 2007–2018\n\n"
       "Objetivo: entender el target, el sesgo por cosecha, los faltantes y qué variables "
       "tienen poder predictivo (IV) **usando solo información disponible al originar**.\n\n"
       "Los datos se preparan con `python -m src.data` (filtra créditos cerrados, define "
       "`target` y elimina columnas de leakage)."),
    code("import sys; sys.path.insert(0, '..')\n"
         "import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns\n"
         "from sklearn.metrics import roc_auc_score\n"
         "from src.data import OUT, LEAKAGE\n"
         "sns.set_theme(style='whitegrid'); FIG = '../reports/figures/'\n"
         "df = pd.read_parquet(OUT)\n"
         "print(df.shape); df['target'].value_counts(normalize=True).round(4)"),
    md("## 1. Default por cosecha y el problema de las cosechas no maduras\n\n"
       "Solo conservamos créditos **cerrados** (Fully Paid / Charged Off). En cosechas recientes "
       "muchos créditos siguen vigentes, así que los cerrados son sobre todo prepagos y defaults "
       "tempranos: la tasa observada está sesgada. Por eso marcamos `mature` = el plazo completo "
       "terminó antes de dic-2018."),
    code("v = df.groupby(['vintage', 'term_m']).agg(n=('target', 'size'), bad_rate=('target', 'mean'),\n"
         "                                          pct_mature=('mature', 'mean')).round(3)\n"
         "v.unstack('term_m')"),
    code("fig, ax = plt.subplots(1, 2, figsize=(13, 4))\n"
         "for t, g in df.groupby('term_m'):\n"
         "    g.groupby('vintage')['target'].mean().plot(ax=ax[0], marker='o', label=f'{t} meses')\n"
         "    g[g.mature].groupby('vintage')['target'].mean().plot(ax=ax[1], marker='o', label=f'{t} meses')\n"
         "ax[0].set_title('Tasa de default — todos los cerrados'); ax[1].set_title('Solo cosechas maduras')\n"
         "for a in ax: a.set_ylabel('bad rate'); a.legend()\n"
         "plt.tight_layout(); plt.savefig(FIG + 'bad_rate_vintage.png', dpi=120); plt.show()"),
    md("**Decisión de muestra:** modelamos solo créditos maduros. Plan de validación:\n"
       "- **Desarrollo:** cosechas 2007–2013 (train / test aleatorio)\n"
       "- **Out-of-time:** 2014–2015 (36m maduros)\n\n"
       "Los de 60 meses solo maduran hasta ~2013, así que en OOT quedan solo de 36m; "
       "se reporta por plazo."),
    code("m = df[df.mature]\n"
         "m.groupby(['vintage', 'term_m']).size().unstack(fill_value=0)"),
    md("## 2. Valores faltantes"),
    code("miss = m.isna().mean().sort_values(ascending=False)\n"
         "print((miss > 0.5).sum(), 'columnas con >50% faltantes')\n"
         "miss[miss > 0].head(40).round(3).to_frame('pct_missing')"),
    md("Muchas variables (`open_acc_6m`, `il_util`, `all_util`, …) solo existen desde ~2016, y "
       "las `sec_app_*` / `*_joint` solo aplican a solicitudes conjuntas (desde 2017). Para cosechas "
       "maduras están casi vacías: se excluyen."),
    code("by_v = m.groupby('vintage').apply(lambda g: g.isna().mean()).T\n"
         "by_v.loc[miss[(miss > 0.05) & (miss < 0.99)].index].round(2)"),
    md("## 3. Benchmark: el grado de Lending Club\n\n"
       "`grade`, `sub_grade` e `int_rate` son **salidas del modelo de LC**. Se conocen al originar, "
       "pero usarlas sería copiar su score. Las excluimos de nuestro modelo y las usamos como "
       "**benchmark** a superar."),
    code("def gini(y, s): return 2 * roc_auc_score(y, s) - 1\n"
         "sg = m['sub_grade'].astype('category').cat.codes\n"
         "dev, oot = m[m.vintage <= 2013], m[m.vintage.between(2014, 2015)]\n"
         "for name, d in [('dev', dev), ('oot', oot)]:\n"
         "    print(f\"{name}: n={len(d):,}  bad={d.target.mean():.3f}  \"\n"
         "          f\"Gini sub_grade={gini(d.target, d.sub_grade.astype('category').cat.codes):.3f}  \"\n"
         "          f\"Gini int_rate={gini(d.target, d.int_rate):.3f}\")"),
    md("## 4. Poder predictivo: Information Value\n\n"
       "Binning óptimo (`optbinning`) sobre desarrollo, variables con <50% faltantes. "
       "Regla usual: IV < 0.02 inútil · 0.02–0.1 débil · 0.1–0.3 media · > 0.3 fuerte "
       "(sospechar leakage si es > 0.5)."),
    code("from optbinning import OptimalBinning\n"
         "EXCL = {'target', 'loan_status', 'issue_d', 'vintage', 'mature', 'grade', 'sub_grade', 'int_rate'}\n"
         "cand = [c for c in m.columns if c not in EXCL and not c.startswith('perf_')\n"
         "        and dev[c].isna().mean() < 0.5]\n"
         "s = dev.sample(min(300_000, len(dev)), random_state=42)\n"
         "rows = []\n"
         "for c in cand:\n"
         "    dt = 'numerical' if pd.api.types.is_numeric_dtype(s[c]) else 'categorical'\n"
         "    ob = OptimalBinning(name=c, dtype=dt, solver='cp', max_n_bins=10)\n"
         "    ob.fit(s[c].values, s['target'].values)\n"
         "    t = ob.binning_table.build()\n"
         "    rows.append((c, dt, t.loc['Totals', 'IV'], len(ob.splits) + 1 if dt == 'numerical' else len(ob.splits)))\n"
         "iv = pd.DataFrame(rows, columns=['var', 'tipo', 'IV', 'bins']).sort_values('IV', ascending=False)\n"
         "iv['fuerza'] = pd.cut(iv.IV, [-1, .02, .1, .3, .5, 99], labels=['inútil', 'débil', 'media', 'fuerte', 'sospechosa'])\n"
         "iv.to_csv('../reports/iv_ranking.csv', index=False)\n"
         "iv.head(30)"),
    code("iv.fuerza.value_counts()"),
    code("top = iv.head(20)\n"
         "plt.figure(figsize=(8, 6)); sns.barplot(data=top, y='var', x='IV', hue='fuerza', dodge=False)\n"
         "plt.title('Top 20 variables por IV (desarrollo 2007–2013)'); plt.tight_layout()\n"
         "plt.savefig(FIG + 'iv_top20.png', dpi=120); plt.show()"),
    md("## 5. Conclusiones\n\nVer celda final generada tras la ejecución (se completa en el README)."),
]
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
p = Path(__file__).resolve().parents[1] / "notebooks" / "01_eda.ipynb"
nbf.write(nb, p)
print(p)
