"""Muestra de modelado y particiones (decisión del EDA, ver 01_eda.ipynb).

- Solo créditos de 36 meses maduros.
- Desarrollo: cosechas 2013–2014 -> train/test 70/30 estratificado.
- Out-of-time: cosecha 2015.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.data import OUT

SEED = 42

# Salidas del modelo de Lending Club (o derivadas de su precio): solo benchmark.
LC_PRICING = ["grade", "sub_grade", "int_rate", "installment"]
# No candidatas: target, fechas, redundantes, constantes en la muestra.
NON_FEATURES = [
    "target", "loan_status", "issue_d", "vintage", "mature", "term_m",
    "funded_amnt",        # ~idéntica a loan_amnt
    "fico_range_high",    # = fico_range_low + 4
    # Políticas/canal de LC, no atributos del solicitante (y cambian entre cosechas):
    "initial_list_status", "disbursement_method",
    # Geografía: proxy sensible en fair lending; se deja fuera del scorecard.
    "addr_state",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Variables derivadas, todas conocidas al originar."""
    inc = df["annual_inc"].where(df["annual_inc"] > 0)
    # Monto solicitado relativo al ingreso: SHAP mostró que loan_amnt importa
    # en combinación con el ingreso (IV de loan_amnt solo: 0.011).
    df["loan_to_income"] = (df["loan_amnt"] / inc).astype("float32")
    return df


def load_splits():
    df = pd.read_parquet(OUT)
    df = df[(df.term_m == 36) & df.mature & df.vintage.between(2013, 2015)].reset_index(drop=True)
    df = add_features(df)
    dev, oot = df[df.vintage <= 2014], df[df.vintage == 2015]
    train, test = train_test_split(dev, test_size=0.3, stratify=dev.target, random_state=SEED)
    return train.reset_index(drop=True), test.reset_index(drop=True), oot.reset_index(drop=True)


def candidate_features(df: pd.DataFrame, max_missing: float = 0.5) -> list[str]:
    excl = set(LC_PRICING + NON_FEATURES)
    return [c for c in df.columns
            if c not in excl and not c.startswith("perf_") and df[c].isna().mean() < max_missing]


# --- métricas de riesgo -------------------------------------------------------
def gini(y, s) -> float:
    return 2 * roc_auc_score(y, s) - 1


def ks(y, s) -> float:
    """KS: máxima separación entre las distribuciones acumuladas de buenos y malos."""
    d = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(s)}).sort_values("s")
    cb = (d.y == 1).cumsum() / (d.y == 1).sum()
    cg = (d.y == 0).cumsum() / (d.y == 0).sum()
    return float((cb - cg).abs().max())


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index con cortes por deciles de la distribución esperada."""
    expected, actual = np.asarray(expected), np.asarray(actual)
    cuts = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    cuts[0], cuts[-1] = -np.inf, np.inf
    e = np.histogram(expected, cuts)[0] / len(expected)
    a = np.histogram(actual, cuts)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(((a - e) * np.log(a / e)).sum())
