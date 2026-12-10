"""Reproduce el proyecto completo con un comando:  python -m src.pipeline

1. Construye data/processed/loans.parquet (si no existe, o con --rebuild).
2. Genera y ejecuta los notebooks 01 → 04, exporta los insumos de la app (app/assets)
   y ejecuta el resumen 00.
3. Exporta el resumen a reports/00_resumen.html (sin código).
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
STEPS = [  # (generador, notebook)
    ("src.make_eda_nb", "01_eda.ipynb"),
    ("src.make_scorecard_nb", "02_scorecard.ipynb"),
    ("src.make_lgbm_nb", "03_lgbm_challenger.ipynb"),
    ("src.make_el_nb", "04_expected_loss_cutoff.ipynb"),
    ("src.make_summary_nb", "00_resumen.ipynb"),
]


def run(cmd, cwd=ROOT):
    print("→", " ".join(str(c) for c in cmd), flush=True)
    # Los subprocesos también imprimen caracteres no-ASCII (Δ, →): forzar UTF-8 en Windows.
    subprocess.run(cmd, cwd=cwd, check=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"})


def main():
    # La consola de Windows (cp1252) no codifica "→" al redirigir la salida a un archivo.
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="reconstruir el parquet desde el CSV crudo")
    args = ap.parse_args()

    from src.data import OUT, RAW, build
    if args.rebuild or not OUT.exists():
        if not RAW.exists():
            sys.exit(f"Falta {RAW}. Descárgalo de Kaggle (ver README).")
        print("→ construyendo", OUT, flush=True)
        build()

    jupyter = [sys.executable, "-m", "jupyter", "nbconvert"]
    for gen, nb in STEPS:
        run([sys.executable, "-m", gen])
        run(jupyter + ["--to", "notebook", "--execute", "--inplace",
                       "--ExecutePreprocessor.timeout=3000", nb], cwd=NB)
        if gen == "src.make_el_nb":  # modelos listos: exportar lo que usa la app
            run([sys.executable, "-m", "src.export_app_assets"])
    run(jupyter + ["--to", "html", "--no-input", "00_resumen.ipynb",
                   "--output-dir", str(ROOT / "reports")], cwd=NB)
    print("\nListo. Resumen: reports/00_resumen.html")


if __name__ == "__main__":
    main()
