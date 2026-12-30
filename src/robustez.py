"""Tenta derrubar o achado H6 (prever AVC hemorragico em 14 dias)."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from limpeza import LIMPO, PREDITORES
from treinar import X_COLS, ic_auc, modelos

Y = "avc_hemorragico_14d"


def oof(d, cols, semente=0):
    return cross_val_predict(modelos()["logistica"], d[cols], d[Y], groups=d.hospital,
                             cv=GroupKFold(5, shuffle=True, random_state=semente), method="predict_proba")[:, 1]


d = pd.read_csv(LIMPO); d["heparina"] = d.heparina_baixa | d.heparina_media
r, y = {}, d[Y].to_numpy()
P = [oof(d, X_COLS, s) for s in range(5)]
r["auc_5_divisoes"] = [round(roc_auc_score(y, p), 3) for p in P]
r["ic95_divisao_0"] = ic_auc(y, P[0], d.hospital.to_numpy())
r["log_loss_modelo_vs_media"] = [round(log_loss(y, P[0]), 5), round(log_loss(y, np.full(len(y), y.mean())), 5)]
base = oof(d, PREDITORES); r["auc_sem_tratamento"] = round(roc_auc_score(y, base), 3)
for t in [0, 1]:
    m = (d.heparina == t).to_numpy(); r[f"auc_sem_tratamento_entre_heparina={t}"] = [round(roc_auc_score(y[m], base[m]), 3), int(y[m].sum())]
c = d[d.tomografia != "nao_fez"].reset_index(drop=True)
r["auc_so_com_tomografia_previa"] = [round(roc_auc_score(c[Y], oof(c, X_COLS)), 3), int(c[Y].sum())]
r["auc_por_pais_excluido"] = {}
for p in ["UK", "ITAL", "SWIT"]:
    f = d.pais == p; q = modelos()["logistica"].fit(d.loc[~f, X_COLS], d.loc[~f, Y]).predict_proba(d.loc[f, X_COLS])[:, 1]
    r["auc_por_pais_excluido"][p] = [round(roc_auc_score(d.loc[f, Y], q), 3), int(d.loc[f, Y].sum())]
json.dump(r, open("resultados/robustez_hemorragico.json", "w"), indent=2); print(json.dumps(r, indent=1))

d["faixa"] = pd.qcut(base, 4, labels=["1 baixo", "2", "3", "4 alto"])
L = []
for (f, h), g in d.groupby(["faixa", "heparina"], observed=True):
    L.append(dict(faixa=f, heparina=h, n=len(g), hemorragico_por_mil=1000 * g[Y].mean(), reincidencia_por_mil=1000 * g.reincidencia_14d.mean()))
t = pd.DataFrame(L); t.to_csv("resultados/heparina_por_faixa_de_risco.csv", index=False); print(t.round(1).to_string())
Z = np.column_stack([np.log(base / (1 - base)), d.heparina]); Z[:, 0] = (Z[:, 0] - Z[:, 0].mean()) / Z[:, 0].std()
ll = lambda X: -log_loss(y, Logistica(alpha=1e-6, max_iter=3000).fit(X, y).predict_proba(X)[:, 1], normalize=False)
from scipy.stats import chi2
from compat import Logistica
print("p interacao heparina x risco (escala relativa):", round(chi2.sf(2 * (ll(np.column_stack([Z, Z[:, 0] * Z[:, 1]])) - ll(Z)), 1), 3))
for g in ["PREV"]:
    print(d.assign(alto=(base >= np.quantile(base, .9))).groupby("alto")[Y].agg(["mean", "sum"]))
print(d.groupby(d.fibrilacao_atrial)[Y].mean().round(4).to_dict(), d.groupby("subtipo")[Y].mean().round(4).to_dict(), d.groupby(pd.cut(d.idade, [0, 60, 70, 80, 100]), observed=True)[Y].mean().round(4).to_dict())
