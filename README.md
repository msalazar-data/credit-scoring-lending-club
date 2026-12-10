# Scoring de crédito con pérdida esperada — Lending Club

Modelo de originación de crédito de punta a punta:
- **Probabilidad de default (PD):** un scorecard WoE/logística, el estándar de la banca, contra un challenger LightGBM con SHAP.
- **Validación:** fuera de tiempo, con métricas de riesgo.
- **Dinero:** la PD se traduce a pérdida esperada (PD × LGD × EAD) y a un **punto de corte con la P&L real** de una cosecha completa.

> 🧮 **App interactiva:** [probar el modelo](https://credit-scoring-lending-club-ggdg6idpmaidmurmkoakwj.streamlit.app/) — captura un solicitante o compara scorecard vs LightGBM en casos reales de 2015
>
> 📄 **Resumen ejecutivo, sin código y explicado paso a paso:** [abrir el resumen](https://msalazar-data.github.io/credit-scoring-lending-club/reports/00_resumen.html) · versión notebook: [`notebooks/00_resumen.ipynb`](notebooks/00_resumen.ipynb)

---

## App interactiva

Una app de Streamlit con dos modos:

- **Capturar solicitud:** introduces los datos de un solicitante y obtienes score, PD, puntos por variable, razones principales, pérdida esperada y la decisión según el costo de fondeo.
- **Casos reales 2015:** 500 solicitudes que los modelos nunca vieron, con el scorecard y el LightGBM monotónico lado a lado: puntos contra SHAP, decisión de cada uno y qué pasó en realidad. Incluye la tabla de desacuerdos de toda la cosecha 2015: con fondeo de 4%, los créditos que solo aprueba LightGBM caen 23.5% y los que solo aprueba el scorecard, 30.0%.

**[Abrir la app](https://credit-scoring-lending-club-ggdg6idpmaidmurmkoakwj.streamlit.app/)** · o localmente:

```bash
streamlit run app/streamlit_app.py
```

## Resultados

**Discriminación (Gini)**, con desarrollo 2013–2014 y prueba out-of-time en la cosecha **2015**:

| Modelo | Test | **OOT 2015** | Brecha train−test |
|---|---|---|---|
| Scorecard (10 variables, puntos PDO) | 0.316 | 0.338 | 0.012 |
| LightGBM monotónico (versión regulatoria) | 0.360 | 0.374 | 0.030 |
| **LightGBM libre** | 0.373 | **0.388** | 0.097 |
| *Benchmark: `sub_grade` de Lending Club* | 0.311 | 0.357 | — |

**Estabilidad:** PSI del score de desarrollo a 2015 = 0.004 en el scorecard y 0.006 en LightGBM.

**Valor en dinero.** Utilidad real de la cosecha 2015 (USD 3,600 M prestados), con la comisión de servicio de 1% y un costo de fondeo de 4% anual. El corte se eligió en desarrollo y se aplicó sin cambios a 2015:

| Estrategia | % aprobado | Utilidad |
|---|---|---|
| Aprobar todo | 100% | USD 7.0 M |
| Ordenar por la tasa de Lending Club | 100% (el corte óptimo es no rechazar) | USD 7.3 M |
| Corte con scorecard | 93% | USD 18.9 M |
| **Corte con LightGBM** | **92%** | **USD 25.0 M** |

![Sensibilidad al costo de fondeo](reports/figures/funding_cost_sensitivity.png)

## Hallazgos principales

1. **La tasa de Lending Club ya compensa casi todo el riesgo.** De 10 grupos de riesgo, 9 son rentables en P&L bruta; solo el peor queda en cero. Ordenar por tasa no sirve para decidir, porque rechazar por tasa alta también rechaza el margen alto. El valor del modelo está en encontrar **créditos mal cotizados**, aquellos cuya tasa no alcanza a cubrir su riesgo.
2. **El valor del modelo crece cuando el margen se aprieta.** La ventaja de LightGBM sobre el scorecard pasa de ~USD 3 M (sin costo de fondeo) a ~USD 6–10 M (con fondeo de 4–6%). Arriba de ~4% de fondeo, aprobar a todos pierde dinero.
3. **SHAP llevó a una mejora del scorecard.** El monto del préstamo tenía IV ≈ 0 en el scorecard pero era la 4ª variable más importante para LightGBM: su efecto depende del ingreso. Al crear `loan_to_income`, el scorecard ganó 1.3 puntos de Gini.
4. **LGD = 88.6% y EAD = 57% del monto**, constantes en todos los niveles de riesgo y cosechas. Es crédito sin garantía: toda la diferenciación de riesgo viene de la PD.

![SHAP](reports/figures/lgbm_shap_beeswarm.png)

## Metodología

| Etapa | Decisión | Por qué |
|---|---|---|
| **Target** | *Charged Off* = 1, *Fully Paid* = 0; se excluyen créditos vigentes | Solo cuentan desenlaces conocidos |
| **Leakage** | Se eliminan 40 columnas posteriores a la originación (pagos, recuperaciones, FICO actualizado, hardship, settlement). Además se audita con datos: ninguna variable supera Gini individual de 0.19 | Un modelo con información del futuro no sirve en producción |
| **Benchmark** | `grade`, `sub_grade`, `int_rate` e `installment` quedan fuera del modelo | Son la salida del modelo de Lending Club |
| **Muestra** | Créditos a 36 meses y maduros. Desarrollo 2013–2014 (70/30) y **OOT 2015** | En cosechas recientes solo se ven los que cerraron antes de tiempo (sesgo). Las variables de buró no existen antes de 2013 |
| **Scorecard** | Binning óptimo monotónico (`optbinning`) → filtros de IV ≥ 0.02 y \|ρ\| ≤ 0.6 → selección forward por Gini → logística → **600 pts = odds 50:1, PDO 20** | Interpretable y auditable; cada rechazo se explica por puntos |
| **Challenger** | LightGBM con 58 variables, faltantes nativos y early stopping; variante con **restricciones monotónicas** | Mide cuánto vale la no linealidad y a qué costo en explicabilidad |
| **Validación** | Gini, KS, PSI/CSI, calibración por decil e intervalo de confianza bootstrap de la diferencia de Gini | Métricas estándar de validación de modelos de riesgo |
| **Pérdida esperada** | PD × LGD × EAD con LGD y EAD observadas en los defaults de desarrollo | Marco de Basilea / IFRS 9 |
| **Punto de corte** | P&L real por crédito (`total_pymnt` incluye recuperaciones) − 1% de comisión − costo de fondeo × saldo-años; corte elegido en desarrollo | Decisión de negocio sin mirar el año de prueba |

## Limitaciones

- Solo créditos a **36 meses**.
- **Población ya aprobada por Lending Club:** no se observan los rechazados (*reject inference*).
- La PD **subestima** la tasa de default de 2015 (13.2% → 14.9%) en 1–2 puntos. El orden es correcto, pero en producción se recalibraría.
- La utilidad no descuenta el valor del dinero en el tiempo ni cobra el capital inmovilizado durante la cobranza.
- La perspectiva es la de un fondeador que elige qué créditos financiar a la tasa ya fijada por Lending Club; no se modela la decisión de precio.

## Trabajo futuro

- **Reject inference** con las solicitudes rechazadas que publica Lending Club.
- **Recalibración de la PD** a la tasa de default más reciente, sin cambiar el ordenamiento.
- **Monitoreo** de la población 2016–2018 con PSI/CSI para definir cuándo reentrenar.
- **Modelo de precio:** decidir la tasa por solicitante a partir de su PD y su pérdida esperada.

## Reproducir

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

1. Descarga `accepted_2007_to_2018Q4.csv.gz` de [Kaggle — Lending Club](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (licencia CC0) y colócalo en `data/raw/`, sin descomprimir. Los datos no se incluyen en el repositorio.
2. Ejecuta todo de principio a fin, unos 10 minutos:

```bash
python -m src.pipeline
```

El comando construye `data/processed/loans.parquet`, genera y ejecuta los notebooks `01` → `04`, exporta los insumos de la app (`app/assets/`), ejecuta el resumen `00` y exporta `reports/00_resumen.html`.

## Estructura

```
src/
  data.py               CSV crudo → créditos cerrados, target, sin leakage → parquet
  sample.py             muestra de modelado, particiones, loan_to_income, Gini/KS/PSI
  make_*_nb.py          generan cada notebook (se editan estos, no los .ipynb)
  export_app_assets.py  scorecard como tabla + muestra 2015 con PD y SHAP precalculados para la app
  pipeline.py           reproduce todo con un comando
app/
  streamlit_app.py      la app; solo necesita pandas, numpy y altair, no los modelos
  assets/               insumos ligeros (~400 KB): tabla de puntos, muestra 2015, parámetros
notebooks/
  00_resumen            el proyecto completo explicado
  01_eda                default por cosecha, faltantes, IV, benchmark
  02_scorecard          binning, WoE, selección, puntos, validación
  03_lgbm_challenger    LightGBM, SHAP, auditoría de leakage, versión monotónica
  04_expected_loss_cutoff  EAD, LGD, pérdida esperada, curvas de aprobación, costo de fondeo
reports/                tablas (.csv), gráficas (figures/) y resumen HTML
models/                 modelos entrenados (no versionados; se regeneran)
```

**Stack:** Python · pandas · scikit-learn · optbinning · LightGBM · SHAP · matplotlib/seaborn · Jupyter · Streamlit
