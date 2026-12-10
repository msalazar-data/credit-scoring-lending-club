"""Exporta lo que necesita la app de Streamlit (app/assets/), sin modelos pesados.

- scorecard_bins.csv : el scorecard como tabla pura (cortes, WoE, puntos). La app lo
  aplica sin optbinning; aquí se valida que reproduce el modelo exactamente.
- sample.parquet     : 500 créditos reales de 2015 (OOT) con PD de ambos modelos,
  valores SHAP del LightGBM monotónico y su desenlace real. Precalculados para que la
  app no necesite lightgbm ni shap.
- params.json        : intercepto/coeficientes, LGD, EAD, umbrales de corte por costo de
  fondeo (mismo procedimiento que notebooks/04 §6), deciles de score y valores típicos.

Uso:  python -m src.export_app_assets   (requiere models/ ya entrenados)
"""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.sample import SEED, candidate_features, gini, load_splits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "app" / "assets"
COSTS = [0.0, 0.02, 0.04, 0.06, 0.08]
FEE = 0.01


def scorecard_table(sc) -> pd.DataFrame:
    """Cortes numéricos + WoE + puntos por bin, en el orden de índice de optbinning."""
    t = sc.table(style="detailed")
    rows = []
    for var in sc.binning_process_.variable_names:
        splits = list(sc.binning_process_.get_binned_variable(var).splits)
        tv = t[t.Variable == var].reset_index(drop=True)
        edges = [-np.inf] + splits + [np.inf]
        for i, r in tv.iterrows():
            kind = r.Bin if r.Bin in ("Special", "Missing") else "range"
            lo, hi = (edges[i], edges[i + 1]) if kind == "range" else (np.nan, np.nan)
            rows.append({"variable": var, "bin_idx": i, "kind": kind, "lo": lo, "hi": hi,
                         "label": r.Bin, "count_pct": r["Count (%)"], "event_rate": r["Event rate"],
                         # El modelo se ajustó con metric_missing=0 / metric_special=0: un faltante
                         # entra a la regresión con WoE 0 (neutral), aunque la tabla muestre su WoE observado.
                         "woe": r.WoE if kind == "range" else 0.0, "woe_observado": r.WoE,
                         "points": r.Points})
    return pd.DataFrame(rows)


def apply_table(tab: pd.DataFrame, X: pd.DataFrame, intercept: float, coefs: dict):
    """Puntos por variable, score total y PD usando solo la tabla (lo mismo que hace la app)."""
    pts, lin = {}, np.full(len(X), intercept)
    for var, g in tab.groupby("variable", sort=False):
        rng = g[g.kind == "range"].sort_values("bin_idx")
        splits = rng.lo.values[1:]
        x = X[var].values.astype(float)
        idx = np.searchsorted(splits, x, side="right")
        woe, p = rng.woe.values[idx], rng.points.values[idx]
        miss = g[g.kind == "Missing"].iloc[0]
        nan = np.isnan(x)
        woe, p = np.where(nan, miss.woe, woe), np.where(nan, miss.points, p)
        pts[var] = p
        lin += coefs[var] * woe
    pts = pd.DataFrame(pts, index=X.index)
    return pts, pts.sum(axis=1), 1 / (1 + np.exp(-lin))


def economics(d: pd.DataFrame) -> pd.DataFrame:
    """Flujos reales por crédito (ver notebooks/04)."""
    d = d.copy()
    rate = d.int_rate / 100
    d["pnl"] = d.perf_total_pymnt - d.funded_amnt - d.perf_collection_recovery_fee
    d["payments"] = d.perf_total_pymnt - d.perf_recoveries
    d["bal_years"] = (d.payments - d.perf_total_rec_prncp).clip(lower=0) / rate
    return d


def best_cut(d: pd.DataFrame, pd_col: str, c: float) -> float:
    """Umbral de PD que maximiza la P&L neta en desarrollo (notebooks/04 §6)."""
    net = d.pnl - FEE * d.payments - c * d.bal_years
    o = net.loc[d[pd_col].sort_values(kind="stable").index]
    cum = o.cumsum().values
    grid = np.arange(0.01, 1.001, 0.01)
    ks = [int(round(a * len(o))) - 1 for a in grid]
    k = ks[int(np.argmax(cum[ks]))]
    return float(d[pd_col].sort_values(kind="stable").iloc[k])


def main():
    train, test, oot = load_splits()
    sc = joblib.load(ROOT / "models" / "scorecard.joblib")
    lgb_m = joblib.load(ROOT / "models" / "lgbm_monotone.joblib")
    vars_ = list(sc.binning_process_.variable_names)
    feats = candidate_features(train)
    cat = [c for c in feats if not pd.api.types.is_numeric_dtype(train[c])]
    levels = {c: sorted(train[c].dropna().unique()) for c in cat}

    def X_lgb(d):
        X = d[feats].copy()
        with warnings.catch_warnings():  # categoría no vista en train → faltante (igual que en notebooks/03)
            warnings.simplefilter("ignore")
            for c in cat:
                X[c] = pd.Categorical(X[c], categories=levels[c])
        return X

    # --- scorecard como tabla + validación contra el modelo original --------------
    tab = scorecard_table(sc)
    intercept = float(sc.estimator_.intercept_[0])
    coefs = dict(zip(vars_, map(float, sc.estimator_.coef_[0])))
    _, score_t, pd_t = apply_table(tab, oot[vars_], intercept, coefs)
    err_pd = np.abs(pd_t - sc.predict_proba(oot[vars_])[:, 1]).max()
    err_sc = np.abs(score_t.values - sc.score(oot[vars_])).max()
    assert err_pd < 1e-9 and err_sc < 1e-6, (err_pd, err_sc)
    print(f"tabla = modelo: max |ΔPD| = {err_pd:.1e}, max |Δscore| = {err_sc:.1e}")

    # --- umbrales de corte (elegidos en test, como en notebooks/04) ----------------
    test = economics(test)
    test["pd_sc"] = sc.predict_proba(test[vars_])[:, 1]
    test["pd_lgbm"] = lgb_m.predict_proba(X_lgb(test))[:, 1]
    cuts = {f"{c:.2f}": {"scorecard": best_cut(test, "pd_sc", c),
                         "lgbm": best_cut(test, "pd_lgbm", c)} for c in COSTS}

    # --- muestra de 2015: 400 al azar + 100 casos de desacuerdo a 4% de fondeo ------
    oot = economics(oot)
    oot["pd_sc"] = pd_t
    oot["score"] = score_t
    oot["pd_lgbm"] = lgb_m.predict_proba(X_lgb(oot))[:, 1]
    approval = {k: {"scorecard": float((oot.pd_sc <= v["scorecard"]).mean()),
                    "lgbm": float((oot.pd_lgbm <= v["lgbm"]).mean())} for k, v in cuts.items()}
    print(f"Gini OOT: scorecard {gini(oot.target, oot.pd_sc):.4f} · LightGBM monotónico {gini(oot.target, oot.pd_lgbm):.4f}")
    # Matriz de acuerdo en TODA la cosecha 2015 (la muestra de 500 es para ver casos, no para medir)
    agree = {}
    for k, v in cuts.items():
        a, b = oot.pd_sc <= v["scorecard"], oot.pd_lgbm <= v["lgbm"]
        net = oot.pnl - FEE * oot.payments - float(k) * oot.bal_years
        agree[k] = [{"grupo": g, "creditos": int(m.sum()), "default": float(oot.target[m].mean()) if m.any() else None,
                     "utilidad_M": float(net[m].sum() / 1e6)}
                    for g, m in [("Ambos aprueban", a & b), ("Solo el scorecard aprueba", a & ~b),
                                 ("Solo LightGBM aprueba", ~a & b), ("Ambos rechazan", ~a & ~b)]]
    c4 = cuts["0.04"]
    disagree = (oot.pd_sc <= c4["scorecard"]) != (oot.pd_lgbm <= c4["lgbm"])
    print("approval OOT @4%:", round((oot.pd_sc <= c4["scorecard"]).mean(), 3),
          round((oot.pd_lgbm <= c4["lgbm"]).mean(), 3), "| desacuerdo:", round(disagree.mean(), 3))
    rng = np.random.default_rng(SEED)
    idx = rng.choice(oot.index, 400, replace=False)
    rest = oot.index[disagree & ~oot.index.isin(idx)]
    idx = np.concatenate([idx, rng.choice(rest, 100, replace=False)])
    s = oot.loc[idx].copy()

    expl = shap.TreeExplainer(lgb_m)(X_lgb(s))
    shap_df = pd.DataFrame(expl.values, columns=[f"shap_{f}" for f in feats], index=s.index)
    base_value = float(np.atleast_1d(expl.base_values)[0])

    keep = (feats + ["target", "loan_status", "issue_d", "funded_amnt", "int_rate", "installment", "sub_grade",
                     "pnl", "payments", "bal_years", "pd_sc", "score", "pd_lgbm"])
    keep = list(dict.fromkeys(keep))
    s = pd.concat([s[keep], shap_df], axis=1).reset_index(drop=True)
    s.insert(0, "caso", np.arange(1, len(s) + 1))
    s["en_muestra_aleatoria"] = s.caso <= 400
    for c in cat:
        s[c] = s[c].astype(str)

    # --- parámetros de pérdida esperada (notebooks/04 §1) ----------------------------
    dev = pd.concat([train, test], ignore_index=True)
    b = dev[dev.target == 1]
    ead = b.funded_amnt - b.perf_total_rec_prncp
    loss = ead - (b.perf_recoveries - b.perf_collection_recovery_fee)
    # Regla de E[P&L] por crédito (notebooks/04 §4): f y r_bad estimados en desarrollo
    de = economics(pd.concat([train, test[train.columns]], ignore_index=True))
    full_int = de.installment * 36 - de.funded_amnt
    F = float(de.pnl[de.target == 0].sum() / full_int[de.target == 0].sum())
    R_BAD = float(de.pnl[de.target == 1].sum() / de.funded_amnt[de.target == 1].sum())
    params = {
        "intercept": intercept, "coefs": coefs, "variables": vars_,
        "LGD": float(loss.sum() / ead.sum()), "EAD_RATIO": float(ead.sum() / b.funded_amnt.sum()),
        "F": F, "R_BAD": R_BAD, "cuts": cuts, "approval_oot": approval, "agreement_oot": agree, "fee": FEE,
        "score_deciles": [float(q) for q in np.quantile(score_t, np.linspace(0.1, 0.9, 9))],
        "defaults": {v: float(train[v].median()) for v in vars_ + ["loan_amnt", "annual_inc"]},
        "shap_base_value": base_value, "lgbm_features": feats,
        "sample_note": "400 créditos al azar de 2015 + 100 casos donde los modelos no coinciden (fondeo 4%)",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT / "scorecard_bins.csv", index=False)
    s.to_parquet(OUT / "sample.parquet", index=False)
    (OUT / "params.json").write_text(json.dumps(params, indent=1, ensure_ascii=False), encoding="utf-8")
    for f in OUT.iterdir():
        print(f"{f.name:20s} {f.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()
