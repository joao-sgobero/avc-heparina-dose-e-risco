"""O dano da heparina cresce com o risco previsto de sangramento? Risco sempre previsto fora da amostra, sem usar o tratamento.
Criterio definido antes: IC95% do contraste (faixa 4 - faixa 1) no excesso de AVC hemorragico acima de zero e direcao
repetida nas divisoes e nos paises. Unidade: eventos por mil pacientes (heparina - sem heparina)."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, cross_val_predict
from limpeza import LIMPO, PREDITORES
from treinar import modelos

H, R = "avc_hemorragico_14d", "reincidencia_14d"
d = pd.read_csv(LIMPO)
d["heparina"] = d.heparina_baixa | d.heparina_media
d["algum_avc"] = d[H] | d[R]
DESF = {"hemorragico": H, "reincidencia": R, "algum_avc": "algum_avc", "sangramento_fora_cerebro": "sangramento_grave_14d",
        "morte_14d": "morte_14d", "morte_dependencia_6m": "morte_ou_dependencia_6m"}


def risco(s):
    return cross_val_predict(modelos()["logistica"], d[PREDITORES], d[H], groups=d.hospital,
                             cv=GroupKFold(5, shuffle=True, random_state=s), method="predict_proba")[:, 1]


def tabela(faixa, trat, usar, linhas=None):
    """diferenca por mil em cada faixa (linhas) e desfecho (colunas)."""
    i = np.flatnonzero(usar) if linhas is None else linhas[usar[linhas]]
    f, t = faixa[i], trat[i]; out = np.empty((4, len(DESF)))
    for j, c in enumerate(DESF.values()):
        y = Yv[c][i]; ok = ~np.isnan(y)
        v = [[y[ok & (f == q) & (t == k)].mean() for k in (1, 0)] for q in range(4)]
        out[:, j] = [1000 * (a - b) for a, b in v]
    return out


Yv = {c: d[c].to_numpy(float) for c in DESF.values()}
g, hep = d.hospital.to_numpy(), d.heparina.to_numpy()
todos = np.ones(len(d), bool)
P = Parallel(n_jobs=4)(delayed(risco)(s) for s in range(12))
F = [pd.qcut(p, 4, labels=False) for p in P]
idx = [np.flatnonzero(g == h) for h in np.unique(g)]; rng = np.random.default_rng(0)
AM = [np.concatenate([idx[k] for k in rng.integers(len(idx), size=len(idx))]) for _ in range(1000)]


def resumo(faixa, trat, usar):
    est = tabela(faixa, trat, usar); B = np.array([tabela(faixa, trat, usar, a) for a in AM])
    ic = lambda b: np.percentile(b, [2.5, 97.5]).round(1).tolist()
    L = [dict(desfecho=n, faixa=q + 1, dif=round(est[q, j], 1), ic95=ic(B[:, q, j])) for j, n in enumerate(DESF) for q in range(4)]
    L += [dict(desfecho=n, faixa="4 menos 1", dif=round(est[3, j] - est[0, j], 1), ic95=ic(B[:, 3, j] - B[:, 0, j])) for j, n in enumerate(DESF)]
    return pd.DataFrame(L)


m = resumo(F[0], hep, todos); m.to_csv("resultados/heparina_por_risco_ic.csv", index=False)
print("PRINCIPAL\n", m.pivot(index="desfecho", columns="faixa", values=["dif"]).to_string()); print(m[m.faixa.isin([1, 4, "4 menos 1"])].to_string())
T = np.array([tabela(f, hep, todos) for f in F])
print("\n12 DIVISOES | contraste hemorragico 4-1:", np.sort(T[:, 3, 0] - T[:, 0, 0]).round(1), "\n algum AVC, faixa 4:", np.sort(T[:, 3, 2]).round(1), "\n algum AVC, faixa 1:", np.sort(T[:, 0, 2]).round(1))
for nome, u in {"UK": d.pais == "UK", "Italia": d.pais == "ITAL", "outros": ~d.pais.isin(["UK", "ITAL"]), "com TC previa": d.tomografia != "nao_fez"}.items():
    t = tabela(F[0], hep, u.to_numpy()); print(f"{nome:14} n={u.sum()} hemorragico por faixa {t[:, 0].round(1)} | algum AVC {t[:, 2].round(1)}")
for nome, col in {"dose baixa": "heparina_baixa", "dose media": "heparina_media"}.items():
    u = ((d[col] == 1) | (d.heparina == 0)).to_numpy(); x = resumo(F[0], d[col].to_numpy(), u)
    print(nome, "\n", x[x.desfecho.isin(["hemorragico", "algum_avc"]) & x.faixa.isin([1, 4, "4 menos 1"])].to_string())
