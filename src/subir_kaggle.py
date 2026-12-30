"""Sobe os notebooks para o Kaggle como PRIVADOS. Exige ~/.kaggle/kaggle.json (nunca passa pelo chat).
Uso:  python src/subir_kaggle.py [nome-do-notebook ...]"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

USUARIO = "joaosgobero"   # ajuste se o seu slug do Kaggle for outro
NOTEBOOKS = ["01_limpeza", "02_replicacao_whiteley_2013", "03_dose_e_risco", "04_modulo_imagem_isles"]
# O servidor de Edimburgo recusa download automatizado, entao os notebooks do IST leem
# de uma copia privada. O codigo deles cai no download quando o dataset nao esta anexado.
DATASET_IST = f"{USUARIO}/ist-corrected-privado"


def subir(nome):
    origem = Path("notebooks") / f"{nome}.ipynb"
    with tempfile.TemporaryDirectory() as tmp:
        destino = Path(tmp)
        (destino / f"{nome}.ipynb").write_text(origem.read_text(encoding="utf-8"), encoding="utf-8")
        meta = {"id": f"{USUARIO}/{nome.replace('_', '-')}", "title": nome.replace("_", " "),
                "code_file": f"{nome}.ipynb", "language": "python", "kernel_type": "notebook",
                "is_private": True, "enable_gpu": False, "enable_internet": True,
                "dataset_sources": [] if nome.startswith("04") else [DATASET_IST], "competition_sources": [], "kernel_sources": []}
        (destino / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(destino)],
                           capture_output=True, text=True)
        print(nome, "->", (r.stdout + r.stderr).strip()[:300])


if __name__ == "__main__":
    if not (Path.home() / ".kaggle" / "kaggle.json").exists():
        sys.exit("Falta ~/.kaggle/kaggle.json. Baixe em kaggle.com/settings > API > Create New Token.")
    for n in (sys.argv[1:] or NOTEBOOKS):
        subir(n)
