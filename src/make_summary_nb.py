"""Genera notebooks/00_resumen.ipynb: el proyecto completo explicado de principio a fin.

Lee los resultados guardados en reports/ y los modelos en models/ (no reentrena).
Ejecutar después con nbconvert y exportar a HTML.
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def img(name, width=900):
    return code(f"Image('../reports/figures/{name}', width={width})")


cells = [
    # ------------------------------------------------------------------ portada
    md("# Scoring de crédito — Lending Club 2007–2018\n"
       "### Resumen del proyecto completo, explicado paso a paso\n\n"
       "Este notebook reúne todo lo que se hizo en los notebooks `01`–`04` y lo explica sin dar "
       "nada por sabido. No reentrena nada: lee los resultados guardados en `reports/` y los "
       "modelos de `models/`.\n\n"
       "**App interactiva:** [probar el modelo](https://credit-scoring-lending-club-ggdg6idpmaidmurmkoakwj.streamlit.app/) — captura un solicitante y obtén score, PD, "
       "puntos y decisión, o compara el scorecard con LightGBM en solicitantes reales de 2015.\n\n"
       "---\n"
       "## Resumen en 1 minuto\n\n"
       "- **Qué se construyó:** dos modelos que estiman la **probabilidad de que un crédito no se pague** "
       "(PD) usando solo lo que se sabe del solicitante el día que pide el préstamo.\n"
       "  - Un **scorecard** de 10 variables, el formato clásico de banca: cada característica suma puntos.\n"
       "  - Un **LightGBM**, un modelo de *machine learning* más potente pero menos transparente.\n"
       "- **Qué tan buenos son:** probados en créditos de **2015**, un año que los modelos nunca vieron:\n"
       "  - El scorecard queda casi empatado con el grado que asigna el propio Lending Club.\n"
       "  - LightGBM **lo supera**.\n"
       "- **Cuánto dinero vale:** con un costo de fondeo realista de 4% anual:\n"
       "  - Aprobar todos los créditos de 2015 deja **USD 7 M** de utilidad.\n"
       "  - Rechazar el 8% más riesgoso según LightGBM la sube a **USD 25 M**.\n"
       "- **Hallazgo de negocio:** la tasa de interés de Lending Club ya compensa casi todo el "
       "riesgo, así que ordenar por tasa no sirve para decidir. El valor del modelo está en "
       "encontrar **créditos mal cotizados**: los que pagan una tasa que no alcanza a cubrir "
       "su riesgo real."),
    code("import sys, warnings; sys.path.insert(0, '..'); warnings.filterwarnings('ignore')\n"
         "import pandas as pd, numpy as np, joblib\n"
         "from IPython.display import Image, display\n"
         "R = '../reports/'\n"
         "pct = lambda cols: {c: '{:.1%}' for c in cols}"),

    # ------------------------------------------------------------------ 1
    md("---\n## 1. El problema\n\n"
       "Un prestamista recibe solicitudes y tiene que decidir **a quién prestarle**. Si presta a "
       "alguien que no paga, pierde casi todo lo prestado. Si rechaza a alguien que sí habría "
       "pagado, deja de ganar los intereses.\n\n"
       "Un **modelo de scoring** ordena a los solicitantes del menos al más riesgoso. Con ese orden "
       "se fija un **punto de corte**: se aprueba a quien queda por encima y se rechaza al resto.\n\n"
       "**Los datos:** créditos personales de Lending Club, una plataforma de préstamos de EE.UU., "
       "originados entre 2007 y 2018: 2.26 millones de créditos con 151 columnas cada uno.\n\n"
       "**Qué es un \"malo\" (default):** un crédito con estatus *Charged Off*, que el prestamista dio "
       "por perdido. Un \"bueno\" es uno *Fully Paid*, que se pagó completo. Los créditos que todavía "
       "estaban vigentes se excluyen, porque aún no sabemos cómo terminan."),

    # ------------------------------------------------------------------ 2
    md("---\n## 2. Preparar los datos: tres trampas que se evitaron\n\n"
       "### Trampa 1 — Usar información del futuro (*leakage*)\n"
       "El archivo trae columnas que solo existen **después** de dar el crédito, como cuánto ha "
       "pagado, cuánto se recuperó o su FICO más reciente. Un modelo que las usa parece excelente "
       "en pruebas pero es inútil en la vida real, porque el día de la solicitud esa información no "
       "existe. Se eliminaron **40 columnas** de este tipo.\n\n"
       "### Trampa 2 — Copiar el modelo de Lending Club\n"
       "`grade`, `sub_grade` e `int_rate` (la calificación y la tasa) son el **resultado del modelo "
       "de Lending Club**. Usarlas sería copiar su score, no construir uno propio. Se excluyeron del "
       "modelo y se usan como **benchmark**, el rival a vencer.\n\n"
       "### Trampa 3 — Cosechas inmaduras\n"
       "Una **cosecha** (*vintage*) es el grupo de créditos originados en un mismo año. En las "
       "cosechas recientes la mayoría de los créditos sigue vigente, así que los que ya cerraron "
       "son sobre todo los que se pagaron antes de tiempo o los que cayeron rápido. Su tasa de "
       "default observada está **sesgada**. La gráfica de la izquierda lo muestra:"),
    img("bad_rate_vintage.png"),
    md("**Decisión de muestra** (con la que se hizo todo lo demás):\n\n"
       "| | Cosechas | Créditos | Uso |\n|---|---|---|---|\n"
       "| **Desarrollo** | 2013–2014 | 263 mil | Entrenar el modelo (70%) y probarlo (30%, *test*) |\n"
       "| **Out-of-time (OOT)** | 2015 | 283 mil | Prueba final en un año que el modelo nunca vio |\n\n"
       "- Solo créditos a **36 meses**, porque los de 60 meses posteriores a 2013 no habían terminado al cierre de los datos.\n"
       "- Se empieza en **2013** porque antes de ese año faltaban casi todas las variables de buró de crédito.\n"
       "- La prueba **out-of-time** es la más exigente y la que usa un banco. Simula lo que pasa en "
       "la realidad: entrenas con el pasado y el modelo tiene que funcionar con clientes nuevos, en "
       "condiciones económicas distintas. En 2015 la tasa de default subió de 13.2% a 14.9%."),

    # ------------------------------------------------------------------ 3
    md("---\n## 3. Cómo se mide si un modelo es bueno\n\n"
       "| Métrica | Qué mide | Cómo se lee |\n|---|---|---|\n"
       "| **Gini** | Qué tan bien **ordena** el modelo: si los malos quedan con más riesgo que los buenos | 0 = al azar · 1 = perfecto. En este dataset 0.30–0.40 es bueno, porque Lending Club ya filtró a los peores solicitantes |\n"
       "| **KS** | La máxima separación entre buenos y malos a lo largo del score | Mayor es mejor; 0.20–0.30 es típico en consumo |\n"
       "| **PSI** | Si la población **cambió** entre desarrollo y el año nuevo | < 0.10 estable · 0.10–0.25 vigilar · > 0.25 el modelo puede estar obsoleto |\n"
       "| **Calibración** | Si la PD estimada **coincide** con la tasa de default real | Que \"10% de PD\" signifique que de verdad cae 1 de cada 10 |\n\n"
       "Ordenar bien (Gini) y estar bien calibrado son cosas distintas. Un modelo puede ordenar "
       "perfecto y aun así decir 10% cuando en realidad es 12%. Para aprobar o rechazar basta con "
       "ordenar bien; para calcular pérdidas en dinero también hace falta la calibración."),

    # ------------------------------------------------------------------ 4
    md("---\n## 4. Modelo 1 — Scorecard (el estándar de la banca)\n\n"
       "### Cómo funciona\n"
       "1. **Agrupar (*binning*).** Cada variable se corta en rangos; por ejemplo, el FICO en "
       "<662, 662–672, 672–687, etc. Los rangos se fuerzan a ser **monotónicos** (a más FICO, "
       "siempre menos riesgo) para que el modelo tenga lógica de negocio.\n"
       "2. **WoE (*Weight of Evidence*).** A cada rango se le asigna un número que dice qué tanto "
       "se inclina hacia buenos o malos.\n"
       "3. **IV (*Information Value*).** Resume qué tan predictiva es la variable completa. Se "
       "descartaron las de IV < 0.02.\n"
       "4. **Selección.** De 58 candidatas, 28 pasaron el filtro de IV y 15 el de correlación (para "
       "no repetir información). Al final se fueron agregando una por una mientras mejoraran el "
       "modelo, y quedaron **10**.\n"
       "5. **Regresión logística y puntos.** El resultado se convierte a una tabla de puntos: "
       "**600 puntos = 50 buenos por cada malo**, y cada **20 puntos más, el riesgo se reduce a la "
       "mitad**. Un score alto significa menos riesgo.\n\n"
       "### Las 10 variables elegidas"),
    code("t = pd.read_csv(R + 'scorecard_table.csv')\n"
         "t = t[~t.Bin.isin(['Special', 'Missing'])]\n"
         "desc = {\n"
         "  'fico_range_low': 'Score FICO del solicitante',\n"
         "  'annual_inc': 'Ingreso anual',\n"
         "  'acc_open_past_24mths': 'Cuentas de crédito abiertas en los últimos 24 meses',\n"
         "  'loan_to_income': 'Monto solicitado / ingreso anual (variable creada)',\n"
         "  'mths_since_recent_inq': 'Meses desde la última consulta al buró',\n"
         "  'bc_open_to_buy': 'Crédito disponible en tarjetas',\n"
         "  'tot_hi_cred_lim': 'Límite de crédito total',\n"
         "  'dti': 'Deuda mensual / ingreso mensual (%)',\n"
         "  'mths_since_recent_bc': 'Meses desde la apertura de la tarjeta más reciente',\n"
         "  'mo_sin_old_rev_tl_op': 'Antigüedad de la línea revolvente más vieja (meses)'}\n"
         "v = (t.groupby('Variable', sort=False)\n"
         "      .agg(IV=('IV', 'sum'), rango_puntos=('Points', lambda p: f'{p.min():.0f} – {p.max():.0f}'),\n"
         "           default_min=('Event rate', 'min'), default_max=('Event rate', 'max')))\n"
         "v.insert(0, 'Qué es', v.index.map(desc))\n"
         "v.style.format({'IV': '{:.3f}', **pct(['default_min', 'default_max'])})"),
    md("Así se lee la tabla, con el FICO como ejemplo: con FICO menor a 662 la tasa de default es "
       "de 18.6% y el solicitante recibe 48 puntos; con FICO de 753 o más baja a 4.5% y recibe 73 "
       "puntos.\n\n"
       "### Ejemplo: dos solicitantes reales de 2015\n"
       "El score se obtiene **sumando los puntos** de cada variable. Esta es la ventaja del "
       "scorecard: cualquier analista o regulador puede ver exactamente por qué alguien sacó lo que sacó."),
    code("from src.sample import load_splits\n"
         "_, _, oot = load_splits()\n"
         "sc = joblib.load('../models/scorecard.joblib')\n"
         "vars_ = list(sc.binning_process_.variable_names)\n"
         "score = pd.Series(sc.score(oot[vars_]), index=oot.index)\n"
         "pts = pd.read_csv(R + 'scorecard_table.csv').set_index(['Variable', 'Bin']).Points\n"
         "ex = {'A (score bajo)': score[score <= score.quantile(.03)].index[0],\n"
         "      'B (score alto)': score[score >= score.quantile(.97)].index[0]}\n"
         "cols = {}\n"
         "for lab, i in ex.items():\n"
         "    x = oot.loc[[i], vars_]\n"
         "    bins = sc.binning_process_.transform(x, metric='bins').iloc[0]\n"
         "    val = x.iloc[0].map(lambda z: 'sin dato' if pd.isna(z) else f'{z:,.2f}'.rstrip('0').rstrip('.'))\n"
         "    p = pd.Series({c: f'{pts[(c, bins[c])]:.0f}' for c in vars_})\n"
         "    val['SCORE TOTAL'], p['SCORE TOTAL'] = '', f'{score[i]:.0f}'\n"
         "    val['PD estimada'], p['PD estimada'] = '', f'{sc.predict_proba(x)[0, 1]:.1%}'\n"
         "    val['¿Pagó? (realidad)'], p['¿Pagó? (realidad)'] = '', 'No (default)' if oot.loc[i, 'target'] else 'Sí'\n"
         "    cols[(f'Solicitante {lab}', 'valor')] = val\n"
         "    cols[(f'Solicitante {lab}', 'puntos')] = p\n"
         "pd.DataFrame(cols)"),
    md("Un caso individual puede salir al revés: un score bajo que sí pagó o uno alto que no. Un "
       "modelo de riesgo no adivina personas, **ordena probabilidades**. Lo que importa es que, en "
       "grupo, los de score bajo caigan mucho más.\n\n"
       "### Resultados del scorecard"),
    code("m = pd.read_csv(R + 'scorecard_metrics.csv', index_col=0)\n"
         "m.style.format({'bad_rate': '{:.1%}', 'n': '{:,.0f}', **{c: '{:.3f}' for c in m.columns[2:]}})"),
    md("- En **test** el scorecard le gana por poco al grado de Lending Club (0.316 vs 0.311).\n"
       "- En **2015 (OOT)** queda 2 puntos debajo (0.338 vs 0.357). Es razonable: Lending Club usa "
       "información que nosotros no tenemos.\n"
       "- Entre train y test casi no cambia: **no hay sobreajuste**, es decir, el modelo no memorizó "
       "los datos de entrenamiento.\n"
       "- **PSI = 0.004**: la población de 2015 es prácticamente igual a la de desarrollo, así que el modelo es estable.\n\n"
       "**¿Ordena bien?** Se dividió 2015 en 10 grupos iguales por score:"),
    code("bands = pd.read_csv(R + 'scorecard_bands_oot.csv')\n"
         "bands['grupo'] = range(1, 11)\n"
         "bands[['grupo', 'score_min', 'score_max', 'pd_media', 'bad_rate_real', 'pct']].set_index('grupo')\\\n"
         "    .style.format({**pct(['pd_media', 'bad_rate_real', 'pct']), 'score_min': '{:.0f}', 'score_max': '{:.0f}'})"),
    md("- El default cae **en escalera**, de ~30% en el grupo de peor score a ~4% en el mejor: el "
       "modelo ordena bien.\n"
       "- La PD estimada queda 1–2 puntos **debajo** de la realidad, porque 2015 fue un año más "
       "malo que el periodo de entrenamiento. Un banco lo corrige recalibrando, sin cambiar el orden."),
    img("scorecard_calibration_oot.png", 600),

    # ------------------------------------------------------------------ 5
    md("---\n## 5. Modelo 2 — LightGBM (el *challenger*)\n\n"
       "### Qué es\n"
       "Un modelo de *gradient boosting*: cientos de árboles de decisión pequeños, donde cada uno "
       "corrige los errores de los anteriores. Usa las **58 variables** sin agruparlas y detecta "
       "**interacciones**, por ejemplo que un DTI alto es más grave cuando además el FICO es bajo. "
       "Un scorecard no puede captar eso.\n\n"
       "En banca se le llama **challenger** al modelo que compite contra el vigente (*champion*) "
       "para ver si vale la pena cambiarlo.\n\n"
       "### Resultados comparados (Gini)"),
    code("c = pd.read_csv(R + 'challenger_metrics.csv', index_col=0)\n"
         "c[['Gini LGBM', 'Gini scorecard', 'Gini LC sub_grade']].style.format('{:.3f}')\\\n"
         "    .highlight_max(axis=1, color='#d4edda')"),
    md("- **LightGBM gana en todo**: en 2015 tiene Gini 0.388, contra 0.338 del scorecard y 0.357 "
       "de Lending Club. La ventaja de 5 puntos sobre el scorecard es estadísticamente sólida "
       "(intervalo de confianza 95%: 4.7–5.3).\n"
       "- **Sobreajuste:** en *train* LightGBM saca 0.47 y en *test* 0.37. Esa brecha "
       "indica que memoriza algo de los datos de entrenamiento (sobreajuste moderado). Como su "
       "desempeño en 2015 se sostiene, no invalida el modelo, pero hay que mencionarlo; más "
       "abajo se muestra una versión que lo corrige.\n\n"
       "### ¿Por qué decide lo que decide? SHAP\n"
       "**SHAP** reparte la predicción de cada cliente entre las variables: cuánto empujó cada una "
       "el riesgo hacia arriba o hacia abajo. En la gráfica:\n"
       "- Cada punto es un cliente de 2015.\n"
       "- El **color** indica el valor de la variable (rojo = alto, azul = bajo).\n"
       "- Los puntos a la **derecha** suben el riesgo; a la izquierda, lo bajan."),
    img("lgbm_shap_beeswarm.png", 750),
    md("Cómo se lee: FICO alto (rojo) cae a la izquierda, o sea que **baja** el riesgo. DTI alto "
       "y `loan_to_income` alto (rojos) caen a la derecha y **suben** el riesgo. Todo tiene sentido "
       "de negocio, y 9 de las 10 variables del scorecard aparecen entre las 15 más importantes de "
       "LightGBM: los dos modelos coinciden en qué importa.\n\n"
       "**Explicación de un cliente individual** (el de mayor riesgo de la muestra). Es el "
       "equivalente de las *reason codes* que se le dan a un solicitante rechazado:"),
    img("lgbm_shap_waterfall.png", 700),
    md("### Una mejora que salió de SHAP\n"
       "En la primera versión, SHAP mostraba que el **monto del préstamo** era muy importante para "
       "LightGBM, pero en el scorecard su IV era casi cero. La explicación: el monto por sí solo no "
       "dice nada, lo que importa es el **monto comparado con el ingreso** (pedir USD 20 mil "
       "ganando 40 mil no es lo mismo que ganando 200 mil). Se creó `loan_to_income` y el "
       "scorecard ganó 1.3 puntos de Gini.\n\n"
       "Además, el máximo de esa variable es exactamente 0.5: Lending Club no presta más de la "
       "mitad del ingreso anual."),
    md("### ¿Hay leakage? Comprobado con datos\n"
       "Las columnas con información del futuro se quitaron al preparar los datos, pero también se "
       "verificó: si alguna variable \"viera el futuro\", por sí sola tendría un Gini altísimo "
       "(0.6–0.9). Estas son las más predictivas, cada una **sola**:"),
    code("u = pd.read_csv(R + 'univariate_gini.csv').head(8)\n"
         "u.set_index('variable').style.format('{:.3f}')"),
    md("La más fuerte (FICO) llega apenas a 0.19, y todas se comportan igual en 2015. **No hay "
       "leakage.** La brecha entre train y test de LightGBM es **sobreajuste**: memoriza patrones del "
       "entrenamiento que no se repiten. Son dos problemas distintos."),
    md("### Versión regulatoria: LightGBM monotónico\n"
       "Un comité de crédito preguntaría: *¿el modelo puede castigar a alguien por tener **más** "
       "ingreso o **mejor** FICO?* En un LightGBM libre, en algún rango, sí. Con **restricciones "
       "monotónicas** se obliga a que el riesgo vaya siempre en una sola dirección con cada "
       "variable (44 de 58 quedaron con dirección fija), igual que en el scorecard."),
    code("cv = pd.read_csv(R + 'challenger_variants.csv', index_col=0)\n"
         "cv.style.format('{:.3f}')"),
    md("- La versión monotónica **reduce la brecha de sobreajuste de 0.10 a 0.03**.\n"
       "- Pierde 1.4 puntos de Gini en 2015 (0.374 contra 0.388), pero **sigue por encima del "
       "scorecard y de Lending Club**.\n"
       "- Es la que se llevaría a producción en un banco regulado. El LightGBM libre se usa en el "
       "análisis de dinero porque mide el máximo valor alcanzable con estos datos."),

    # ------------------------------------------------------------------ 6
    md("---\n## 6. Del riesgo al dinero: pérdida esperada\n\n"
       "La fórmula estándar de la banca (Basilea / IFRS 9):\n\n"
       "$$\\text{Pérdida esperada} = PD \\times LGD \\times EAD$$\n\n"
       "| Término | Significado | Valor estimado |\n|---|---|---|\n"
       "| **PD** | Probabilidad de default | La da el modelo, distinta para cada cliente |\n"
       "| **EAD** (*Exposure at Default*) | Cuánto se debía al momento de caer | **57%** del monto: cuando el cliente cae ya pagó parte |\n"
       "| **LGD** (*Loss Given Default*) | Qué fracción de lo que se debía se pierde | **88.6%**: es crédito sin garantía y la cobranza recupera solo ~11% |\n\n"
       "La LGD y la EAD resultaron **iguales en todos los niveles de riesgo y en todos los años**, "
       "así que se usan como constantes. Toda la diferencia entre clientes viene de la PD."),
    img("ead_lgd_dist.png", 800),
    md("### El hallazgo clave: la tasa de interés ya cubre casi todo el riesgo\n"
       "Créditos de 2015 en 10 grupos según LightGBM, del 1 (menor riesgo) al 10 (mayor), con lo "
       "que **realmente** pasó con el dinero:"),
    code("e = pd.read_csv(R + 'el_by_decile_oot.csv', index_col=0)\n"
         "e[['fondeado_M', 'EL_%', 'perdida_%', 'retorno_%']].rename(columns={\n"
         "    'fondeado_M': 'Prestado (USD M)', 'EL_%': 'Pérdida esperada', 'perdida_%': 'Pérdida real', 'retorno_%': 'Retorno neto'})\\\n"
         "    .style.format({'Prestado (USD M)': '{:,.0f}', **pct(['Pérdida esperada', 'Pérdida real', 'Retorno neto'])})"),
    md("- La pérdida crece de 1.4% en el grupo 1 a 18.9% en el grupo 10, pero **9 de los 10 grupos "
       "ganan dinero**. Lending Club cobra más tasa a los más riesgosos, y eso compensa.\n"
       "- Solo el grupo 10 queda en **cero**.\n"
       "- La pérdida esperada (6.6%) quedó debajo de la real (7.6%), otra vez porque 2015 fue un año peor.\n\n"
       "**Conclusión:** la pregunta de negocio no es *\"¿quién es riesgoso?\"* sino *\"¿a quién le "
       "estamos cobrando una tasa que no alcanza para su riesgo?\"*"),
    img("approval_curves_oot.png"),
    md("La gráfica muestra, para cada porcentaje de solicitudes aprobadas (eje X), cómo le iría al "
       "portafolio según qué modelo se use para elegir:\n"
       "- **Izquierda:** con cualquier modelo, aprobar menos baja la tasa de default.\n"
       "- **Derecha:** aun así, la utilidad total **siempre sube** al aprobar más, porque casi todo "
       "es rentable.\n"
       "- Ordenar por la tasa de Lending Club (línea punteada) es casi tan malo como ordenar al azar."),

    # ------------------------------------------------------------------ 7
    md("---\n## 7. Punto de corte con costos reales\n\n"
       "Las cifras anteriores no incluían dos costos que en la realidad existen:\n"
       "- **Comisión de servicio:** Lending Club cobra 1% de cada pago.\n"
       "- **Costo de fondeo:** el dinero que se presta cuesta, sea por intereses de deuda o por el "
       "rendimiento que piden los inversionistas.\n\n"
       "Para cada costo de fondeo se buscó el **mejor porcentaje de aprobación usando solo los "
       "datos de desarrollo**, y ese corte se aplicó tal cual a 2015. Así es como se haría en la "
       "vida real: el corte se decide antes de conocer el año."),
    code("s = pd.read_csv(R + 'funding_cost_sensitivity_oot.csv', index_col=0)\n"
         "out = pd.DataFrame({\n"
         "  'Aprobar todo': s['P&L aprobar todo (M)'],\n"
         "  'LightGBM: utilidad': s['LightGBM P&L (M)'], 'LightGBM: % aprobado': s['LightGBM aprob.'],\n"
         "  'Scorecard: utilidad': s['Scorecard P&L (M)'], 'Scorecard: % aprobado': s['Scorecard aprob.'],\n"
         "  'Orden por tasa LC': s['LC int_rate P&L (M)']})\n"
         "out.index = [f'{c:.0%}' for c in out.index]; out.index.name = 'Costo de fondeo anual'\n"
         "print('Utilidad real de la cosecha 2015, USD millones')\n"
         "out.style.format({**{c: '{:,.1f}' for c in out.columns}, **pct(['LightGBM: % aprobado', 'Scorecard: % aprobado'])})"),
    img("funding_cost_sensitivity.png"),
    md("**Lectura:**\n"
       "1. **La comisión sola cuesta USD 38 M** (de 230 a 192 M).\n"
       "2. **El punto de equilibrio está en ~4% de costo de fondeo.** Arriba de eso, aprobar a todos pierde dinero.\n"
       "3. **Con fondeo de 4%:** aprobar todo deja USD 7 M; el corte con LightGBM, rechazando solo "
       "el 8% más riesgoso, deja **USD 25 M**, 3.5 veces más.\n"
       "4. **Con fondeo de 6%:** el modelo reduce la pérdida a la mitad (−44 contra −85 M), pero no "
       "la elimina. Con ese costo hay que subir tasas; ningún corte salva el negocio.\n"
       "5. **Con fondeo de 8%:** la mejor decisión es no prestar.\n"
       "6. **El valor de LightGBM sobre el scorecard crece cuando el margen se aprieta:** de ~USD 3 M "
       "sin costo de fondeo a ~USD 6–10 M con fondeo de 4–6%."),

    # ------------------------------------------------------------------ 8
    md("---\n## 8. Conclusiones, limitaciones y trabajo futuro\n\n"
       "### Conclusiones\n"
       "- Se construyó un **scorecard interpretable** de 10 variables que iguala al grado de Lending "
       "Club en desarrollo y queda a 2 puntos de Gini en 2015, con estabilidad excelente (PSI 0.004).\n"
       "- Un **LightGBM** gana 5 puntos de Gini más y supera a Lending Club, a costa de menos transparencia.\n"
       "- Traducido a dinero, con fondeo de 4% el corte de LightGBM **triplica la utilidad** de la "
       "cosecha 2015 rechazando 8% de las solicitudes.\n\n"
       "### ¿Cuál usar?\n"
       "Depende del contexto:\n"
       "- **Banco regulado:** el **scorecard**, o el **LightGBM monotónico** si el área de "
       "validación acepta un modelo de *machine learning*. Ambos garantizan que ninguna variable "
       "castiga en la dirección equivocada.\n"
       "- **Fintech o fondeador con márgenes estrechos:** **LightGBM** con SHAP para las explicaciones. "
       "Sus ~USD 6 M extra por cosecha justifican el costo de gobernarlo.\n\n"
       "### Limitaciones\n"
       "- Solo créditos a **36 meses**.\n"
       "- **Población ya filtrada por Lending Club:** no vemos a los rechazados, lo que se conoce "
       "como sesgo de *reject inference*.\n"
       "- La **PD quedó subestimada** en 2015; en producción se recalibraría.\n"
       "- La utilidad **no descuenta el valor del dinero en el tiempo** ni el capital que queda "
       "inmovilizado durante la cobranza.\n"
       "- **El LightGBM libre tiene sobreajuste moderado** (brecha de 0.10 de Gini entre train y "
       "test); la versión monotónica lo baja a 0.03.\n\n"
       "### Trabajo futuro\n"
       "1. **Reject inference:** incorporar las solicitudes rechazadas que publica Lending Club "
       "para corregir el sesgo de entrenar solo con créditos aprobados.\n"
       "2. **Recalibración de la PD:** ajustar el nivel de la PD con la tasa de default más reciente "
       "observada, sin cambiar el ordenamiento, para que la pérdida esperada coincida con la real.\n"
       "3. **Monitoreo:** seguir con PSI y CSI la población de solicitantes de 2016–2018 para "
       "detectar cuándo el modelo necesita reentrenarse.\n"
       "4. **Modelo de precio:** pasar de decidir *a quién* fondear a decidir *a qué tasa*, usando "
       "la PD y la pérdida esperada de cada solicitante."),

    # ------------------------------------------------------------------ 9
    md("---\n## Anexo — Mapa del proyecto\n\n"
       "| Archivo | Qué hace |\n|---|---|\n"
       "| `src/data.py` | Lee el CSV crudo, filtra créditos cerrados, define el target, elimina leakage → `data/processed/loans.parquet` |\n"
       "| `src/sample.py` | Muestra de modelado (36m, 2013–2015), particiones, variable `loan_to_income`, métricas Gini/KS/PSI |\n"
       "| `notebooks/01_eda.ipynb` | Exploración: default por cosecha, faltantes, IV, benchmark de LC |\n"
       "| `notebooks/02_scorecard.ipynb` | Binning, WoE, selección de variables, logística, puntos, validación |\n"
       "| `notebooks/03_lgbm_challenger.ipynb` | LightGBM, comparación, SHAP, auditoría de leakage, versión monotónica |\n"
       "| `notebooks/04_expected_loss_cutoff.ipynb` | EAD, LGD, pérdida esperada, curvas de aprobación, costo de fondeo |\n"
       "| `src/make_*_nb.py` | Generan cada notebook (se editan estos, no los `.ipynb`) |\n"
       "| `src/pipeline.py` | Reproduce todo de principio a fin con un comando |\n"
       "| `models/` | Modelos entrenados (`scorecard.joblib`, `lgbm.joblib`, `lgbm_monotone.joblib`) |\n"
       "| `reports/` | Tablas (`.csv`) y gráficas (`figures/`) |\n\n"
       "**Reproducir todo:** `python -m src.pipeline` (construye los datos, ejecuta los notebooks "
       "01 → 04 y este resumen, y exporta el HTML)."),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
p = Path(__file__).resolve().parents[1] / "notebooks" / "00_resumen.ipynb"
nbf.write(nb, p)
print(p)
