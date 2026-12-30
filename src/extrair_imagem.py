"""Le do ISLES'24 so mascaras e dados clinicos (sem baixar as tomografias) e guarda
as coordenadas em mm dos voxels marcados, um .npz pequeno por paciente. Retoma de onde parou."""
import gzip
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import nibabel as nib
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

URL = "datasets/hugging-science/isles24-stroke/data/train-{:05d}-of-00149.parquet"
CLINICAS = ["age", "sex", "nihss_admission", "mrs_admission", "mrs_3month"]
MASCARAS = ["lvo_mask", "cow_segmentation", "lesion_mask"]
SAIDA = Path("dados/isles_compacto")


def ler_mascara(campo):
    if not campo or not campo["bytes"]:
        return None
    b = campo["bytes"]
    m = nib.Nifti1Image.from_bytes(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b)
    a = np.rint(np.asanyarray(m.dataobj)).astype(np.uint8)
    ijk = np.argwhere(a)
    return nib.affines.apply_affine(m.affine, ijk).astype(np.float32), a[tuple(ijk.T)], abs(np.linalg.det(m.affine[:3, :3])), m.affine, a.shape


def extrair(i, fs):
    destino = SAIDA / f"{i:03d}.npz"
    if destino.exists():
        return
    for tentativa in range(3):
        try:
            with fs.open(URL.format(i), "rb", block_size=2**17) as f:
                r = pq.ParquetFile(f, pre_buffer=False).read(columns=["subject_id", *MASCARAS, *CLINICAS]).to_pylist()[0]
            break
        except OSError:
            if tentativa == 2:
                raise
    d = {"subject_id": r["subject_id"], "sex": r["sex"] or ""}
    d |= {c: np.nan if r[c] is None else float(r[c]) for c in CLINICAS if c != "sex"}
    for k in MASCARAS:
        m = ler_mascara(r[k])
        if m is not None:
            d |= {f"{k}_xyz": m[0], f"{k}_rotulo": m[1], f"{k}_voxel_mm3": m[2], f"{k}_affine": m[3], f"{k}_shape": m[4]}
    if len(d.get("lesion_mask_xyz", [])) > 20000:  # lesao grande: amostra p/ desenho, volume exato guardado
        n = len(d["lesion_mask_xyz"]); s = np.random.default_rng(i).choice(n, 20000, replace=False)
        d["lesao_n_voxels"] = n
        d["lesion_mask_xyz"], d["lesion_mask_rotulo"] = d["lesion_mask_xyz"][s], d["lesion_mask_rotulo"][s]
    else:
        d["lesao_n_voxels"] = len(d.get("lesion_mask_xyz", []))
    np.savez_compressed(destino, **d)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 149
    SAIDA.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem(token=False)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda i: extrair(i, fs), range(n)))
    print(len(list(SAIDA.glob("*.npz"))), "pacientes")
