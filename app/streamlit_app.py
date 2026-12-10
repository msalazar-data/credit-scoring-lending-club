"""App de originación: scorecard (captura manual) y scorecard vs LightGBM en créditos reales 2015.

Correr:  streamlit run app/streamlit_app.py
Insumos: app/assets/ (generados por `python -m src.export_app_assets`). La app no necesita
optbinning, lightgbm ni shap: el scorecard se aplica como tabla y las PD/SHAP del LightGBM
vienen precalculadas para la muestra.
"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ASSETS = Path(__file__).parent / "assets"
REPO = "https://github.com/msalazar-data/credit-scoring-lending-club"
RESUMEN = "https://msalazar-data.github.io/credit-scoring-lending-club/reports/00_resumen.html"
RED, GREEN, BLUE, GREY = "#b8432f", "#2e7d5b", "#1f4e79", "#d9dde3"

# Variables del scorecard: etiqueta, captura y texto de razón (carta de rechazo).
SPEC = {
    "fico_range_low": dict(label="Puntaje FICO", min=660, max=845, step=5,
                           reason="Puntaje FICO bajo"),
    "annual_inc": dict(label="Ingreso anual (USD)", min=5_000, max=500_000, step=1_000,
                       reason="Ingreso bajo"),
    "acc_open_past_24mths": dict(label="Cuentas abiertas en los últimos 24 meses", min=0, max=40, step=1,
                                 reason="Muchas cuentas abiertas recientemente"),
    "loan_to_income": dict(label="Monto / ingreso", reason="Monto alto en relación con el ingreso"),
    "mths_since_recent_inq": dict(label="Meses desde la última consulta al buró", min=0, max=24, step=1,
                                  reason="Consultas recientes al buró de crédito",
                                  missing="Sin consultas en los últimos 2 años"),
    "bc_open_to_buy": dict(label="Crédito disponible en tarjetas bancarias (USD)", min=0, max=200_000,
                           step=500, reason="Poco crédito disponible en tarjetas"),
    "tot_hi_cred_lim": dict(label="Límite de crédito total (USD)", min=0, max=2_000_000, step=5_000,
                            reason="Límite de crédito total bajo"),
    "dti": dict(label="Deuda / ingreso mensual, sin hipoteca (%)", min=0.0, max=40.0, step=0.5,
                reason="Endeudamiento alto respecto al ingreso"),
    "mths_since_recent_bc": dict(label="Meses desde la tarjeta bancaria más reciente", min=0, max=400,
                                 step=1, reason="Tarjeta bancaria abierta recientemente"),
    "mo_sin_old_rev_tl_op": dict(label="Antigüedad de la cuenta revolvente más vieja (meses)", min=0,
                                 max=700, step=6, reason="Historial de crédito revolvente corto"),
}
NO_CARD = {"bc_open_to_buy", "mths_since_recent_bc"}  # faltan si no tiene tarjeta bancaria

LGBM_LABELS = {
    "loan_amnt": "Monto solicitado", "emp_length_y": "Antigüedad laboral", "home_ownership": "Vivienda",
    "verification_status": "Ingreso verificado", "purpose": "Destino del crédito",
    "delinq_2yrs": "Atrasos 30+ días (2 años)", "inq_last_6mths": "Consultas al buró (6 meses)",
    "open_acc": "Cuentas abiertas", "pub_rec": "Registros públicos negativos", "revol_bal": "Saldo revolvente",
    "revol_util": "Uso de línea revolvente (%)", "total_acc": "Cuentas totales",
    "credit_hist_m": "Antigüedad crediticia (meses)", "mort_acc": "Créditos hipotecarios",
    "num_tl_op_past_12m": "Cuentas abiertas (12 meses)", "avg_cur_bal": "Saldo promedio por cuenta",
    "total_bc_limit": "Límite total en tarjetas", "percent_bc_gt_75": "% tarjetas usadas >75%",
    "bc_util": "Uso de tarjetas (%)", "tot_cur_bal": "Saldo total", "total_rev_hi_lim": "Límite revolvente",
    "mo_sin_rcnt_tl": "Meses desde la cuenta más reciente", "num_actv_rev_tl": "Cuentas revolventes activas",
    "total_bal_ex_mort": "Saldo sin hipoteca", "pct_tl_nvr_dlq": "% cuentas nunca atrasadas",
    "application_type": "Tipo de solicitud", "num_rev_accts": "Cuentas revolventes",
}


@st.cache_data
def load():
    tab = pd.read_csv(ASSETS / "scorecard_bins.csv")
    sample = pd.read_parquet(ASSETS / "sample.parquet")
    params = json.loads((ASSETS / "params.json").read_text(encoding="utf-8"))
    return tab, sample, params


def label(var):
    return SPEC.get(var, {}).get("label") or LGBM_LABELS.get(var, var)


def score_one(x: dict, tab: pd.DataFrame, p: dict):
    """Aplica el scorecard a un solicitante. Devuelve (detalle por variable, score, PD)."""
    rows, lin = [], p["intercept"]
    for var in p["variables"]:
        g = tab[tab.variable == var]
        rng = g[g.kind == "range"].sort_values("bin_idx")
        v = x.get(var)
        if v is None or pd.isna(v):
            r = g[g.kind == "Missing"].iloc[0]
        else:
            r = rng.iloc[int(np.searchsorted(rng.lo.values[1:], float(v), side="right"))]
        lin += p["coefs"][var] * r.woe
        rows.append({"variable": var, "Variable": label(var), "valor": v, "rango": r.label,
                     "puntos": r.points, "máximo": g[g.kind != "Special"].points.max(),
                     "default del rango": r.event_rate})
    d = pd.DataFrame(rows)
    d["déficit"] = d["máximo"] - d["puntos"]
    return d, float(d.puntos.sum()), float(1 / (1 + np.exp(-lin)))


def reasons(d: pd.DataFrame, n=3):
    top = d[d["déficit"] > 0].sort_values("déficit", ascending=False).head(n)
    out = []
    for r in top.itertuples():
        s = SPEC.get(r.variable, {})
        if pd.isna(r.valor):
            txt = ("No tiene tarjeta bancaria" if r.variable in NO_CARD else s.get("missing", f"Sin dato: {label(r.variable)}"))
            txt += " (el modelo le da un puntaje neutral)"
        else:
            txt = s.get("reason", label(r.variable))
        out.append(f"{txt} (−{r.déficit:.0f} pts)")
    return out


def points_chart(d: pd.DataFrame):
    d = d.assign(eje=[f"{v}  ({p:.0f} de {m:.0f})" for v, p, m in zip(d.Variable, d.puntos, d["máximo"])])
    base = alt.Chart(d).encode(y=alt.Y("eje:N", sort=list(d.eje), title=None,
                                       axis=alt.Axis(labelLimit=380)))
    mx = base.mark_bar(color=GREY, size=16).encode(x=alt.X("máximo:Q", title="Puntos"))
    got = base.mark_bar(color=BLUE, size=16).encode(
        x="puntos:Q",
        tooltip=["Variable", alt.Tooltip("rango:N", title="Rango"), "puntos", "máximo",
                 alt.Tooltip("default del rango:Q", format=".1%")])
    return (mx + got).properties(height=34 * len(d))


def shap_chart(row: pd.Series, feats: list, k=10):
    v = pd.Series({f: row[f"shap_{f}"] for f in feats})
    top = v.reindex(v.abs().sort_values(ascending=False).index[:k])
    rest = v.drop(top.index).sum()
    d = pd.DataFrame({"Variable": [label(f) for f in top.index] + [f"Otras {len(v) - k} variables"],
                      "valor": [row[f] for f in top.index] + [None],
                      "aporte": list(top.values) + [rest]})
    d["efecto"] = np.where(d.aporte > 0, "Sube el riesgo", "Baja el riesgo")
    d["valor"] = d.valor.map(lambda x: "" if x is None or (isinstance(x, float) and np.isnan(x))
                             else (f"{x:,.2f}" if isinstance(x, float) else str(x)))
    return alt.Chart(d).mark_bar(size=16).encode(
        y=alt.Y("Variable:N", sort=list(d.Variable), title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X("aporte:Q", title="Aporte a la PD (log-odds)"),
        color=alt.Color("efecto:N", scale=alt.Scale(domain=["Sube el riesgo", "Baja el riesgo"],
                                                    range=[RED, GREEN]), legend=None),
        tooltip=["Variable", alt.Tooltip("valor:N", title="Valor"), alt.Tooltip("aporte:Q", format="+.3f")],
    ).properties(height=34 * len(d))


def decile(score, p):
    """1 = 10% más riesgoso de la cosecha 2015 … 10 = 10% menos riesgoso."""
    return int(np.searchsorted(p["score_deciles"], score, side="right")) + 1


def badge(ok: bool, yes="Aprueba", no="Rechaza"):
    return f":green-badge[✓ {yes}]" if ok else f":red-badge[✗ {no}]"


# --------------------------------------------------------------------------------------
st.set_page_config(page_title="Scoring de crédito · Lending Club", page_icon="📊", layout="wide")
tab, sample, p = load()
feats = p["lgbm_features"]

with st.sidebar:
    st.header("Política de crédito")
    cost = st.select_slider("Costo de fondeo anual", options=[0.0, 0.02, 0.04, 0.06, 0.08], value=0.04,
                            format_func=lambda c: f"{c:.0%}")
    key = f"{cost:.2f}"
    cut_sc, cut_lg = p["cuts"][key]["scorecard"], p["cuts"][key]["lgbm"]
    st.markdown(
        f"Con fondeo de **{cost:.0%}**, el corte que maximiza la utilidad (elegido en datos de "
        f"desarrollo) es:\n\n"
        f"- Scorecard: aprobar si **PD ≤ {cut_sc:.1%}** · aprueba {p['approval_oot'][key]['scorecard']:.0%} de 2015\n"
        f"- LightGBM monotónico: aprobar si **PD ≤ {cut_lg:.1%}** · aprueba {p['approval_oot'][key]['lgbm']:.0%} de 2015")
    st.caption("Más caro el fondeo → menos margen por crédito → corte más estricto.")
    st.divider()
    st.markdown(f"[Código en GitHub]({REPO}) · [Resumen del proyecto]({RESUMEN})")

st.title("Scoring de crédito con pérdida esperada")
st.markdown("Créditos de consumo de **Lending Club** a 36 meses. Modelos entrenados con 2013–2014; "
            "todo lo que se muestra aquí se evalúa en **2015**, datos que los modelos nunca vieron.")

t1, t2 = st.tabs(["📝 Capturar solicitud (scorecard)", "⚖️ Casos reales 2015: scorecard vs LightGBM"])

# ---------------------------------------------------------------- modo 1: captura
with t1:
    st.markdown("Captura una solicitud y obtén el score, la probabilidad de default (PD), los puntos "
                "por variable y la decisión. Los valores iniciales son la mediana de los solicitantes.")
    dflt = p["defaults"]
    c1, c2, c3 = st.columns(3)
    x = {}
    with c1:
        st.subheader("Solicitud")
        amount = st.number_input("Monto solicitado (USD)", 1_000, 40_000, int(round(dflt["loan_amnt"], -2)), 500)
        rate = st.number_input("Tasa de interés anual (%)", 5.0, 30.0, 12.0, 0.25,
                               help="La fija Lending Club según su grado; no entra al cálculo de la PD.") / 100
        s = SPEC["annual_inc"]
        x["annual_inc"] = st.number_input(s["label"], s["min"], s["max"], int(round(dflt["annual_inc"], -3)), s["step"])
        x["loan_to_income"] = amount / x["annual_inc"]
        st.metric("Monto / ingreso", f"{x['loan_to_income']:.1%}")
        s = SPEC["dti"]
        x["dti"] = st.number_input(s["label"], s["min"], s["max"], float(round(dflt["dti"] * 2) / 2), s["step"])
    with c2:
        st.subheader("Buró de crédito")
        for var in ["fico_range_low", "acc_open_past_24mths", "tot_hi_cred_lim", "mo_sin_old_rev_tl_op"]:
            s = SPEC[var]
            x[var] = st.number_input(s["label"], s["min"], s["max"],
                                     int(min(max(dflt[var], s["min"]), s["max"])), s["step"])
        s = SPEC["mths_since_recent_inq"]
        no_inq = st.checkbox(s["missing"])
        x["mths_since_recent_inq"] = np.nan if no_inq else st.number_input(
            s["label"], s["min"], s["max"], int(dflt["mths_since_recent_inq"]), s["step"])
    with c3:
        st.subheader("Tarjetas bancarias")
        no_card = st.checkbox("No tiene tarjeta de crédito bancaria")
        for var in ["bc_open_to_buy", "mths_since_recent_bc"]:
            s = SPEC[var]
            x[var] = np.nan if no_card else st.number_input(
                s["label"], s["min"], s["max"], int(round(dflt[var], -2 if var == "bc_open_to_buy" else 0)), s["step"])
    # Variables que no tengan control propio (por si el scorecard cambia al reentrenar)
    for var in p["variables"]:
        x.setdefault(var, dflt.get(var, np.nan))

    det, score, pd_ = score_one(x, tab, p)
    inst = amount * (rate / 12) / (1 - (1 + rate / 12) ** -36)
    full_int = inst * 36 - amount
    el = pd_ * p["LGD"] * p["EAD_RATIO"] * amount
    epnl = (1 - pd_) * p["F"] * full_int + pd_ * p["R_BAD"] * amount

    st.divider()
    ok = pd_ <= cut_sc
    (st.success if ok else st.error)(
        f"**{'Aprobar' if ok else 'Rechazar'}**: PD de {pd_:.1%} {'≤' if ok else '>'} corte de {cut_sc:.1%} "
        f"(fondeo de {cost:.0%}).", icon="✅" if ok else "❌")
    m = st.columns(4)
    m[0].metric("Score", f"{score:.0f}", help="600 puntos = momios 50:1 de pagar; cada 20 puntos duplican los momios.")
    m[1].metric("PD (probabilidad de default)", f"{pd_:.1%}")
    m[2].metric("Decil de riesgo en 2015", f"{decile(score, p)} de 10", help="1 = 10% más riesgoso.")
    m[3].metric("Pérdida esperada", f"${el:,.0f}", help="PD × LGD × EAD. "
                f"LGD = {p['LGD']:.1%}, EAD = {p['EAD_RATIO']:.1%} del monto (promedios de desarrollo).")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Puntos por variable")
        st.caption("Azul: puntos obtenidos. Gris: máximo posible de esa variable. Pasa el cursor para ver el rango y su tasa de default.")
        st.altair_chart(points_chart(det), width="stretch")
    with right:
        st.subheader("Razones principales")
        rs = reasons(det)
        if rs:
            st.markdown("Las variables donde el solicitante pierde más puntos frente al máximo:\n\n" +
                        "\n".join(f"{i}. {r}" for i, r in enumerate(rs, 1)))
        else:
            st.markdown("El solicitante obtiene el máximo de puntos en todas las variables.")
        st.caption("Es la lógica de las *adverse action notices* que exige la regulación de EE. UU. "
                   "al rechazar un crédito.")
        st.subheader("Economía del crédito")
        st.markdown(
            f"- Pago mensual: **${inst:,.0f}** · interés contractual a 36 meses: **${full_int:,.0f}**\n"
            f"- Utilidad esperada antes de fondeo: **${epnl:,.0f}**\n")
        st.caption(f"E[utilidad] = (1 − PD) × {p['F']:.0%} del interés (los buenos prepagan) "
                   f"− PD × {-p['R_BAD']:.1%} del monto (lo que se pierde en un default). No descuenta el costo de fondeo; el punto de "
                   "corte de la barra lateral sí lo incluye.")

# ---------------------------------------------------------------- modo 2: casos reales
with t2:
    sample = sample.copy()
    sample["aprueba_sc"] = sample.pd_sc <= cut_sc
    sample["aprueba_lg"] = sample.pd_lgbm <= cut_lg
    sample["desacuerdo"] = sample.aprueba_sc != sample.aprueba_lg
    st.markdown(
        f"Solicitudes **reales de 2015** con sus 58 variables. El scorecard usa 10; el LightGBM "
        f"monotónico, las 58. Se ven ambas explicaciones de la misma decisión y lo que pasó en "
        f"realidad. Muestra: {p['sample_note']}.")

    dis = sample[sample.desacuerdo]
    st.subheader(f"¿Quién tiene razón cuando no coinciden? Toda la cosecha 2015, fondeo {cost:.0%}")
    ag = pd.DataFrame(p["agreement_oot"][key])
    ag.columns = ["Grupo", "Créditos", "Default real", "Utilidad neta (USD M)"]
    st.dataframe(ag.style.format({"Créditos": "{:,}", "Default real": "{:.1%}",
                                  "Utilidad neta (USD M)": "{:+.1f}"}, na_rep="—"),
                 hide_index=True, width="content")
    sc_only, lg_only = ag.iloc[1], ag.iloc[2]
    if sc_only["Créditos"] and lg_only["Créditos"]:
        st.caption(f"Los créditos que solo uno de los modelos aprueba deciden cuál es mejor. Los que aprueba "
                   f"solo LightGBM caen {lg_only['Default real']:.1%} y dejan {lg_only['Utilidad neta (USD M)']:+.1f} M; "
                   f"los que aprueba solo el scorecard caen {sc_only['Default real']:.1%} y dejan "
                   f"{sc_only['Utilidad neta (USD M)']:+.1f} M.")
    else:
        st.caption("Con este costo de fondeo uno de los modelos no aprueba nada que el otro rechace.")
    st.subheader("Caso por caso")
    f1, f2 = st.columns([1, 3])
    only_dis = f1.toggle("Solo casos en desacuerdo", value=True)
    pool = dis if only_dis and len(dis) else sample
    status = lambda t: "Default" if t == 1 else "Pagó"
    opts = pool.caso.tolist()
    if st.session_state.get("caso") not in opts:
        st.session_state["caso"] = opts[0]
    if f1.button("🎲 Caso al azar"):
        st.session_state["caso"] = int(np.random.default_rng().choice(opts))
    fmt = {r.caso: (f"Caso {r.caso} · score {r.score:.0f} · PD scorecard {r.pd_sc:.1%} / "
                    f"LightGBM {r.pd_lgbm:.1%} · {status(r.target)}") for r in pool.itertuples()}
    caso = f2.selectbox("Solicitante", opts, key="caso", format_func=fmt.get)
    row = sample.set_index("caso").loc[caso]

    det2, score2, pd2 = score_one({v: row[v] for v in p["variables"]}, tab, p)
    m = st.columns(4)
    m[0].metric("Scorecard · PD", f"{row.pd_sc:.1%}", f"score {score2:.0f}", delta_color="off", delta_arrow="off")
    m[0].markdown(badge(row.pd_sc <= cut_sc))
    m[1].metric("LightGBM monotónico · PD", f"{row.pd_lgbm:.1%}")
    m[1].markdown(badge(row.pd_lgbm <= cut_lg))
    m[2].metric("Qué pasó", "Default" if row.target == 1 else "Pagó", str(row.loan_status), delta_color="off", delta_arrow="off")
    m[2].markdown(badge(row.target == 0, "Pagó completo", "Cayó en default"))
    m[3].metric("Resultado para el inversionista", f"${row.pnl:,.0f}",
                f"${row.funded_amnt:,.0f} al {row.int_rate:.1f}% · {row.sub_grade}",
                delta_color="off", delta_arrow="off")

    l2, r2 = st.columns(2)
    with l2:
        st.subheader("Scorecard: puntos por variable")
        st.caption("Azul: puntos obtenidos. Gris: máximo posible.")
        st.altair_chart(points_chart(det2), width="stretch")
        rs = reasons(det2)
        if rs:
            st.markdown("**Razones principales:** " + "; ".join(rs) + ".")
    with r2:
        st.subheader("LightGBM: explicación SHAP")
        st.caption("Cuánto mueve cada variable el riesgo frente al solicitante promedio. "
                   ":red[**Rojo**] sube la PD, :green[**verde**] la baja.")
        st.altair_chart(shap_chart(row, feats), width="stretch")

    with st.expander("Ver las 58 variables del solicitante"):
        vals = pd.DataFrame({"Variable": [label(f) for f in feats], "Código": feats,
                             "Valor": [row[f] for f in feats],
                             "Aporte SHAP": [row[f"shap_{f}"] for f in feats]})
        vals["En el scorecard"] = vals["Código"].isin(p["variables"]).map({True: "Sí", False: ""})
        vals["Valor"] = vals["Valor"].astype(str)
        st.dataframe(vals.sort_values("Aporte SHAP", key=abs, ascending=False), hide_index=True,
                     width="stretch")

st.divider()
st.caption("Proyecto de portafolio con datos públicos de Lending Club (2007–2018, licencia CC0). "
           "No es una herramienta de crédito real.")
