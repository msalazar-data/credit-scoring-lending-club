"""Carga y preparación del dataset Lending Club (accepted 2007–2018Q4).

Produce `data/processed/loans.parquet`: solo créditos cerrados, con target de
default y únicamente variables conocidas al momento de originar (más unas
pocas columnas de desempeño guardadas aparte para LGD/EAD, prefijo `perf_`).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "accepted_2007_to_2018Q4.csv.gz"
OUT = ROOT / "data" / "processed" / "loans.parquet"

# Fin de los datos: último mes de originación observado.
DATA_END = pd.Timestamp("2018-12-01")

BAD = {"Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"}
GOOD = {"Fully Paid", "Does not meet the credit policy. Status:Fully Paid"}

# Columnas que solo existen DESPUÉS de originar (leakage) o son identificadores /
# texto libre. Nunca deben entrar al modelo de PD.
LEAKAGE = [
    # desempeño del crédito
    "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv",
    "total_rec_prncp", "total_rec_int", "total_rec_late_fee", "recoveries",
    "collection_recovery_fee", "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d",
    "last_credit_pull_d", "last_fico_range_high", "last_fico_range_low",
    "pymnt_plan", "funded_amnt_inv",
    # hardship / settlement: ocurren cuando el crédito ya está en problemas
    "hardship_flag", "hardship_type", "hardship_reason", "hardship_status",
    "deferral_term", "hardship_amount", "hardship_start_date", "hardship_end_date",
    "payment_plan_start_date", "hardship_length", "hardship_dpd",
    "hardship_loan_status", "orig_projected_additional_accrued_interest",
    "hardship_payoff_balance_amount", "hardship_last_payment_amount",
    "debt_settlement_flag", "debt_settlement_flag_date", "settlement_status",
    "settlement_date", "settlement_amount", "settlement_percentage",
    "settlement_term",
]
DROP_OTHER = [
    "id", "member_id", "url", "desc", "title", "emp_title", "zip_code",
    "policy_code",  # constante
]
# Desempeño que sí conservamos (renombrado `perf_*`) para LGD/EAD, no para PD.
PERF_KEEP = ["total_rec_prncp", "recoveries", "collection_recovery_fee", "total_pymnt"]


def _to_month(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="%b-%Y", errors="coerce")


def build(raw: Path = RAW, out: Path = OUT) -> pd.DataFrame:
    df = pd.read_csv(raw, low_memory=False)
    df = df[df["loan_status"].isin(BAD | GOOD)].copy()
    df["target"] = df["loan_status"].isin(BAD).astype("int8")

    for c in PERF_KEEP:
        df[f"perf_{c}"] = df[c]
    df = df.drop(columns=[c for c in LEAKAGE + DROP_OTHER if c in df.columns])

    df["issue_d"] = _to_month(df["issue_d"])
    df["vintage"] = df["issue_d"].dt.year.astype("int16")
    df["term_m"] = df["term"].str.extract(r"(\d+)").astype(float).astype("int16")
    # Maduro = el plazo completo cabe antes del fin de datos. En cosechas no maduras
    # solo vemos créditos que ya cerraron (prepagos o defaults tempranos) => sesgo.
    df["mature"] = (df["issue_d"] + pd.to_timedelta(df["term_m"] * 30.44, unit="D")) <= DATA_END

    ecl = _to_month(df["earliest_cr_line"])
    df["credit_hist_m"] = ((df["issue_d"] - ecl).dt.days / 30.44).round()
    df = df.drop(columns=["earliest_cr_line", "term"])
    if "sec_app_earliest_cr_line" in df:
        sec = _to_month(df["sec_app_earliest_cr_line"])
        df["sec_app_credit_hist_m"] = ((df["issue_d"] - sec).dt.days / 30.44).round()
        df = df.drop(columns=["sec_app_earliest_cr_line"])

    df["emp_length_y"] = (
        df["emp_length"].str.replace("< 1", "0", regex=False).str.extract(r"(\d+)")[0].astype(float)
    )
    df = df.drop(columns=["emp_length"])
    if not pd.api.types.is_numeric_dtype(df["revol_util"]):
        df["revol_util"] = df["revol_util"].str.rstrip("%").astype(float)

    # float64 -> float32 para ahorrar memoria
    f = df.select_dtypes("float64").columns
    df[f] = df[f].astype("float32")

    out.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index(drop=True).to_parquet(out, index=False)
    return df


if __name__ == "__main__":
    d = build()
    print(d.shape, d["target"].mean().round(4))
