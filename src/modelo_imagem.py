"""O local da obstrucao (3D) melhora a previsao de incapacidade em 3 meses (mRS > 2)?"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import ndimage as ndi
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from compat import Logistica

COMPACTO, RES = Path("dados/isles_compacto"), Path("resultados")
# Rotulos TopCoW: 1 basilar, 2/3 ACP D/E, 4/6 carotida D/E, 5/7 ACM D/E, 8/9 comunicantes post., 10 com. ant., 11/12/15 ACA
VASO = {1: "posterior", 2: "posterior", 3: "posterior", 8: "posterior", 9: "posterior", 4: "carotida", 6: "carotida",
        5: "cerebral_media", 7: "cerebral_media", 10: "cerebral_anterior", 11: "cerebral_anterior", 12: "cerebral_anterior", 15: "cerebral_anterior"}
CLINICO = ["idade", "homem", "nihss"]
IMAGEM = ["dist_linha_media_mm", "altura_mm", "circulacao_posterior", "n_focos"]


def referencia(z):
    """Origem comum entre pacientes: ponto medio das carotidas (x) e centro delas (y, z)."""
    c, q = z["cow_segmentation_xyz"], z["cow_segmentation_rotulo"]
    d, e = c[q == 4], c[q == 6]
    if len(d) and len(e):
        return (np.median(d, 0) + np.median(e, 0)) / 2
    return None  # sem as duas carotidas a linha media nao e confiavel


def medidas(z):
    r = dict(id=str(z["subject_id"]), idade=float(z["age"]), homem={"M": 1., "F": 0.}.get(str(z["sex"]), np.nan),
             nihss=float(z["nihss_admission"]), mrs_3m=float(z["mrs_3month"]),
             lesao_ml=float(z["lesao_n_voxels"] * z["lesion_mask_voxel_mm3"] / 1000))
    p, c, o = z["lvo_mask_xyz"], z["cow_segmentation_xyz"], referencia(z)
    if not len(p):
        return r | dict(n_focos=0., vaso="sem_marcacao")
    ijk = np.rint((p - z["lvo_mask_affine"][:3, 3]) @ np.linalg.inv(z["lvo_mask_affine"][:3, :3]).T).astype(int)
    ijk -= ijk.min(0); g = np.zeros(ijk.max(0) + 1, bool); g[tuple(ijk.T)] = True
    lab, n = ndi.label(g, np.ones((3, 3, 3))); foco = lab[tuple(ijk.T)]
    maior = p[foco == np.bincount(foco).argmax()].mean(0)
    r["n_focos"] = float(n)
    dist = np.linalg.norm(c - maior, axis=1)
    r["vaso"] = VASO.get(int(z["cow_segmentation_rotulo"][dist.argmin()]), "outro")
    r["circulacao_posterior"] = float(r["vaso"] == "posterior")
    if o is not None:
        x, _, h = maior - o
        r |= dict(dist_linha_media_mm=abs(x), altura_mm=h, lado="direito" if x > 0 else "esquerdo")
    return r


def prever(X, y):
    """Media das previsoes fora da amostra em 40 x 5-fold."""
    s = np.zeros(len(y))
    for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=40, random_state=0).split(X, y):
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Logistica(alpha=1.0, max_iter=2000))
        s[te] += m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return s / 40


def avaliar(d):
    d = d.dropna(subset=["mrs_3m"]); y = (d.mrs_3m > 2).to_numpy(int)
    grupos = {"clinico": CLINICO, "imagem": IMAGEM, "clinico+imagem": CLINICO + IMAGEM, "clinico+lesao_tardia": CLINICO + ["log_lesao"]}
    P = {k: prever(d[v].to_numpy(float), y) for k, v in grupos.items()}
    rng = np.random.default_rng(0); B = []
    while len(B) < 2000:
        i = rng.integers(len(y), size=len(y))
        if 0 < y[i].sum() < len(y):
            B.append({k: roc_auc_score(y[i], p[i]) for k, p in P.items()})
    B = pd.DataFrame(B); ic = lambda s: np.percentile(s, [2.5, 97.5]).round(3).tolist()
    out = dict(n=len(y), eventos=int(y.sum()), brier_baseline=brier_score_loss(y, np.full(len(y), y.mean())))
    for k, p in P.items():
        out[k] = dict(auc=round(roc_auc_score(y, p), 3), ic95=ic(B[k]), brier=round(brier_score_loss(y, p), 3))
    for k in ["clinico+imagem", "clinico+lesao_tardia"]:
        out[f"ganho_auc_{k}"] = dict(valor=round(out[k]["auc"] - out["clinico"]["auc"], 3), ic95=ic(B[k] - B["clinico"]))
    return out


def pontos(p, nome, cor, tam, op=1.):
    return go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers", name=nome, marker=dict(size=tam, color=cor, opacity=op))


def salvar(tr, titulo, arq):
    fig = go.Figure(tr)
    fig.update_layout(title=titulo, scene=dict(aspectmode="data", xaxis_title="esquerda ← → direita (mm)", yaxis_title="trás ← → frente (mm)",
                      zaxis_title="baixo ← → cima (mm)"), legend=dict(itemsizing="constant"), margin=dict(l=0, r=0, b=0, t=50))
    fig.write_html(RES / arq, include_plotlyjs="cdn")


def figuras(Z, d):
    ok = [z for z in Z if referencia(z) is not None and len(z["lvo_mask_xyz"])]
    # Exemplo: circulo arterial mais completo entre os casos com lesao de 20 a 100 mL
    ml = lambda z: float(z["lesao_n_voxels"] * z["lesion_mask_voxel_mm3"] / 1000)
    ex = max((z for z in ok if 20 < ml(z) < 100), key=lambda z: (len(set(z["cow_segmentation_rotulo"].tolist())), len(z["cow_segmentation_xyz"])))
    o = referencia(ex)
    salvar([pontos(ex["lesion_mask_xyz"][::4] - o, "lesão (ressonância dias depois)", "#8da0cb", 2, .15),
            pontos(ex["cow_segmentation_xyz"] - o, "artérias", "#d95f02", 2, .6), pontos(ex["lvo_mask_xyz"] - o, "ponto da obstrução", "black", 5)],
           f"Obstrução, artérias e lesão ({ex['subject_id']})", "obstrucao_3d.html")
    m = d.set_index("id").mrs_3m
    c = {k: np.array([z["lvo_mask_xyz"].mean(0) - referencia(z) for z in ok if f(m[str(z["subject_id"])])])
         for k, f in {"bom": lambda v: v <= 2, "ruim": lambda v: v > 2}.items()}
    salvar([pontos(ex["cow_segmentation_xyz"] - o, "artérias (1 paciente, só referência)", "#bbbbbb", 2, .4),
            pontos(c["bom"], "independente em 3 meses", "#1b9e77", 5), pontos(c["ruim"], "dependente ou óbito", "#d62728", 5)],
           "Onde estava a obstrução de cada paciente", "todas_obstrucoes_3d.html")


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    Z = [dict(np.load(f)) for f in sorted(COMPACTO.glob("*.npz"))]
    d = pd.DataFrame([medidas(z) for z in Z]); d["log_lesao"] = np.log1p(d.lesao_ml)
    d.to_csv(RES / "medidas_imagem.csv", index=False)
    print(d.describe().T[["count", "mean", "min", "50%", "max"]].round(1)); print(d.vaso.value_counts().to_dict(), d.lado.value_counts().to_dict())
    print(d.assign(ruim=(d.mrs_3m > 2).where(d.mrs_3m.notna())).groupby("vaso").ruim.agg(["count", "mean"]))
    r = avaliar(d); json.dump(r, open(RES / "metricas_imagem.json", "w"), indent=2); print(json.dumps(r, indent=1))
    figuras(Z, d)
