"""Comparacao direta media vs baixa (as duas sorteadas no IST), por risco hemorragico previsto.
Escala absoluta (por mil) e relativa (OR): a diferenca entre as duas e o ponto central do achado.
IC95% por bootstrap de hospitais."""
import json

import numpy as np
import pandas as pd
from scipy.stats import chi2

from replicacao import VAR_HEMO, ajustar, carregar, logito, verossimilhanca
from compat import Logistica

DESF = {"hemorragico": "hemorragia grave (cerebral ou fora)", "hemorragia_cerebral": "hemorragia cerebral",
        "avc_isquemico": "AVC isquemico novo", "morte_dependencia": "morte ou dependencia"}


def dif_por_mil(g, col, desf):
    a, b = g[g[col] == 1][desf].dropna(), g[g[col] == 0][desf].dropna()
    return 1000 * (a.mean() - b.mean()) if len(a) > 10 and len(b) > 10 else np.nan


def por_quartil(d, col, q):
    return np.array([[dif_por_mil(d[q == k], col, y) for y in DESF] for k in range(1, 5)])


def bootstrap(d, col, q, n=600):
    idx = [np.flatnonzero(d.hospital.to_numpy() == h) for h in d.hospital.unique()]
    rng, B = np.random.default_rng(0), []
    for _ in range(n):
        i = np.concatenate([idx[k] for k in rng.integers(len(idx), size=len(idx))])
        B.append(por_quartil(d.iloc[i].reset_index(drop=True), col, q[i]))
    return np.array(B)


def tabela(d, col, q, rotulo):
    est, B = por_quartil(d, col, q), bootstrap(d, col, q)
    L = []
    for j, (chave, nome) in enumerate(DESF.items()):
        for k in range(4):
            ic = np.nanpercentile(B[:, k, j], [2.5, 97.5])
            L.append(dict(comparacao=rotulo, desfecho=nome, quartil=k + 1, dif_por_mil=round(est[k, j], 1),
                          ic_inf=round(ic[0], 1), ic_sup=round(ic[1], 1)))
        ic = np.nanpercentile(B[:, 3, j] - B[:, 0, j], [2.5, 97.5])
        L.append(dict(comparacao=rotulo, desfecho=nome, quartil="Q4-Q1", dif_por_mil=round(est[3, j] - est[0, j], 1),
                      ic_inf=round(ic[0], 1), ic_sup=round(ic[1], 1)))
    return pd.DataFrame(L)


def teste_interacao(d, col, z, y):
    k = d.dropna(subset=[y]); zz = (z[k.index] - z[k.index].mean()) / z[k.index].std()
    t, alvo = k[col].to_numpy(float), k[y].to_numpy(int)
    base = np.column_stack([zz, t]); cheio = np.column_stack([base, zz * t])
    lr = 2 * (verossimilhanca(cheio, alvo) - verossimilhanca(base, alvo))
    m = Logistica(alpha=1e-6, max_iter=5000).fit(cheio, alvo)
    return dict(p_escala_relativa=round(float(chi2.sf(max(lr, 0), 1)), 3), OR_interacao=round(float(np.exp(m.coef_[0, -1])), 3))


if __name__ == "__main__":
    d = carregar()
    ph = ajustar(d, VAR_HEMO, "hemorragico")[0]           # risco previsto fora da amostra, sem o tratamento
    q = np.asarray(pd.qcut(ph, 4, labels=False)) + 1
    r = {"risco_hemorragico_previsto_por_quartil_pct": [round(100 * ph[q == k].mean(), 2) for k in range(1, 5)]}

    T = [tabela(d[d.dose_baixa == 0].reset_index(drop=True), "dose_media", q[d.dose_baixa == 0], "media vs nenhuma"),
         tabela(d[d.dose_media == 0].reset_index(drop=True), "dose_baixa", q[d.dose_media == 0], "baixa vs nenhuma"),
         tabela(d[d.heparina == 1].reset_index(drop=True), "dose_media", q[d.heparina == 1], "media vs baixa")]
    t = pd.concat(T, ignore_index=True); t.to_csv("resultados/dose_por_risco.csv", index=False)

    for rot, m in [("media vs nenhuma", d[d.dose_baixa == 0]), ("baixa vs nenhuma", d[d.dose_media == 0]), ("media vs baixa", d[d.heparina == 1])]:
        m = m.reset_index(drop=True); z = logito(ajustar(m, VAR_HEMO, "hemorragico")[0])
        col = "dose_baixa" if rot.startswith("baixa") else "dose_media"
        r[rot] = {y: teste_interacao(m, col, z, y) for y in ["hemorragico", "hemorragia_cerebral", "morte_dependencia"]}
    json.dump(r, open("resultados/dose_interacoes.json", "w"), indent=2)
    print(json.dumps(r, indent=1))
    for c in t.comparacao.unique():
        print(f"\n### {c.upper()} (por mil)")
        print(t[t.comparacao == c].pivot(index="desfecho", columns="quartil", values="dif_por_mil").to_string())
    print("\nCOM IC95%, hemorragia grave e cerebral:")
    print(t[t.desfecho.str.contains("hemorragia")].to_string(index=False))
