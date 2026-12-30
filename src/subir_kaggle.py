"""Sobe os notebooks para o Kaggle. Exige ~/.kaggle/kaggle.json (nunca passa pelo chat).
Uso:  python src/subir_kaggle.py [nome-do-notebook ...]"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

USUARIO = "joaosgobero"   # ajuste se o seu slug do Kaggle for outro
# O Kaggle exige que o titulo resolva para o mesmo slug do id, senao cria outro notebook.
TITULOS = {
    "01_limpeza": "AVC 01 Limpeza do International Stroke Trial",
    "02_replicacao_whiteley_2013": "AVC 02 Replicando Whiteley 2013",
    "03_dose_e_risco": "AVC 03 Dose de heparina e risco do paciente",
    "04_modulo_imagem_isles": "AVC 04 Local da obstrucao em 3D",
}
NOTEBOOKS = ["01_limpeza", "02_replicacao_whiteley_2013", "03_dose_e_risco", "04_modulo_imagem_isles"]
# O servidor de Edimburgo recusa download automatizado, entao os notebooks do IST leem
# de um espelho publico (ODC-By, com atribuicao). O codigo cai no download quando
# o dataset nao esta anexado.
DATASET_IST = f"{USUARIO}/international-stroke-trial-ist"


def subir(nome):
    origem = Path("notebooks") / f"{nome}.ipynb"
    with tempfile.TemporaryDirectory() as tmp:
        destino = Path(tmp)
        (destino / f"{nome}.ipynb").write_text(origem.read_text(encoding="utf-8"), encoding="utf-8")
        meta = {"id": f"{USUARIO}/" + TITULOS[nome].lower().replace(" ", "-"), "title": TITULOS[nome],
                "code_file": f"{nome}.ipynb", "language": "python", "kernel_type": "notebook",
                "is_private": False, "enable_gpu": False, "enable_internet": True,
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
