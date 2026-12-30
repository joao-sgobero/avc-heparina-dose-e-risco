"""Efeito medio dos tratamentos (sorteados, por intencao de tratar) e teste de personalizacao."""
import numpy as np
import pandas as pd
from scipy.stats import chi2
from limpeza import LIMPO
from compat import Logistica

DESFECHOS = ["reincidencia_14d", "avc_hemorragico_14d", "sangramento_grave_14d", "morte_14d", "morte_ou_dependencia_6m"]


def efeito(d, trat, y):
    d = d.dropna(subset=[y])
    a, b = d.loc[d[trat] == 1, y], d.loc[d[trat] == 0, y]
    p1, p0 = a.mean(), b.mean()
    ep = np.sqrt(p1 * (1 - p1) / len(a) + p0 * (1 - p0) / len(b))
    return dict(tratamento=trat, desfecho=y, com=100 * p1, sem=100 * p0, dif_por_mil=1000 * (p1 - p0),
                ic_inf=1000 * (p1 - p0 - 1.96 * ep), ic_sup=1000 * (p1 - p0 + 1.96 * ep))


def loglik(X, y):
    m = Logistica(alpha=1e-8, max_iter=10000, tol=1e-8).fit(X, y)
    p = m.predict_proba(X)[:, 1]
    return np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


def interacao(d, trat, y, mod):
    d = d[(d[mod] != "desconhecido")].dropna(subset=[y])
    M = d[[mod]] if d[mod].dtype.kind in "if" else pd.get_dummies(d[mod], drop_first=True)
    M = M.astype(float); M = (M - M.mean()) / M.std()
    t = d[trat].to_numpy(float)[:, None]
    base = np.hstack([M, t]); Y = d[y].to_numpy(float)
    lr = 2 * (loglik(np.hstack([base, M.to_numpy() * t]), Y) - loglik(base, Y))
    return dict(tratamento=trat, desfecho=y, modificador=mod, p=chi2.sf(max(lr, 0), M.shape[1]))


if __name__ == "__main__":
    d = pd.read_csv(LIMPO)
    d["heparina"] = d.heparina_baixa | d.heparina_media
    e = pd.DataFrame([efeito(d, t, y) for t in ["aspirina", "heparina"] for y in DESFECHOS])
    e.to_csv("resultados/efeito_tratamento.csv", index=False); print(e.round(2).to_string())
    i = pd.DataFrame([interacao(d, t, y, m) for t in ["aspirina", "heparina"] for y in ["reincidencia_14d", "morte_ou_dependencia_6m"]
                      for m in ["fibrilacao_atrial", "idade", "subtipo", "pressao_sistolica", "tomografia"]])
    i["p_bonferroni"] = (i.p * len(i)).clip(upper=1)
    i.to_csv("resultados/interacoes.csv", index=False); print(i.round(3).to_string())
    print("\nFibrilacao atrial:"); print(pd.DataFrame([dict(fa=f, **efeito(d[d.fibrilacao_atrial == f], t, y)) for f in ["sim", "nao"]
          for t in ["aspirina", "heparina"] for y in ["reincidencia_14d", "avc_hemorragico_14d", "morte_ou_dependencia_6m"]]).round(2).to_string())
