"""Replica em IST o metodo de Whiteley et al. 2013 (Lancet Neurol 12:539-545) e acrescenta a camada de DOSE.

Eles desenvolveram os dois modelos no IST e testaram nos outros quatro ensaios; para o IST sozinho
disseram apenas "resultados semelhantes", sem numeros. Aqui esses numeros aparecem.
Diferencas declaradas: o IST nao tem NIHSS (eles usaram um algoritmo do IST-3, nao publicado aqui),
entao a gravidade e um indice proprio; nao ha imputacao multipla (usamos 'desconhecido' como categoria).
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from limpeza import BRUTO
from compat import Logistica

PY_SEED = 0
# Variaveis dos modelos de 2013 (Tabela 3). Gravidade = indice proprio, no lugar do NIHSS.
VAR_TROMBO = ["idade", "fibrilacao_atrial", "infarto_visivel_tc", "gravidade"]
VAR_HEMO = ["idade", "fibrilacao_atrial", "gravidade"]
logito = lambda p: np.log(p / (1 - p))


def carregar():
    b = pd.read_csv(BRUTO, encoding="cp1250", low_memory=False)
    d = pd.DataFrame({"hospital": b.HOSPNUM, "pais": b.COUNTRY, "idade": b.AGE.astype(float)})
    d["fibrilacao_atrial"] = b.RATRIAL.eq("Y").astype(float)      # fase piloto (984) nao coletou: entra como 0
    d["fa_desconhecida"] = b.RATRIAL.isna().astype(int)
    d["infarto_visivel_tc"] = b.RVISINF.eq("Y").astype(float)
    # Gravidade: inconsciente/sonolento + n de deficits + sindrome total da circulacao anterior (TACS)
    deficits = sum(b[f"RDEF{i}"].eq("Y").astype(int) for i in range(1, 9))
    d["gravidade"] = (b.RCONSC.map({"F": 0, "D": 3, "U": 6}).fillna(0) + deficits + 3 * b.STYPE.eq("TACS")).astype(float)
    d["heparina"] = b.RXHEP.isin(["L", "M", "H"]).astype(int)
    d["dose_baixa"] = b.RXHEP.eq("L").astype(int)
    d["dose_media"] = b.RXHEP.isin(["M", "H"]).astype(int)        # H = codigo de M na fase piloto
    d["aspirina"] = b.RXASP.eq("Y").astype(int)
    # Desfechos em 14 dias, como no artigo
    d["trombotico"] = ((b.ISC14 == 1) | (b.DVT14 == 1) | (b.PE14 == 1)).astype(int)  # sem IAM: MI14 esta no dicionario, nao no CSV publico
    d["hemorragico"] = ((b.H14 == 1) | (b.TRAN14 == 1)).astype(int)   # intracraniano OU extracraniano grave
    d["hemorragia_cerebral"] = b.H14.astype(int)
    d["morte_dependencia"] = b.OCCODE.map({1: 1, 2: 1, 3: 0, 4: 0})
    d["avc_isquemico"] = b.ISC14.astype(int)
    return d[b.DDIAGHA.ne("Y")].reset_index(drop=True)             # exclui AVC hemorragico no diagnostico final


def ajustar(d, cols, y):
    """Modelo do artigo (regressao logistica) + risco previsto fora da amostra, por hospital."""
    X, alvo = d[cols].to_numpy(float), d[y].to_numpy(int)
    m = Logistica(alpha=1e-6, max_iter=5000).fit(X, alvo)
    p = cross_val_predict(m, X, alvo, groups=d.hospital, cv=GroupKFold(5), method="predict_proba")[:, 1]
    razoes = dict(zip(cols, np.exp(m.coef_[0]).round(3)))
    return p, dict(OR=razoes, auc_aparente=round(roc_auc_score(alvo, m.predict_proba(X)[:, 1]), 3),
                   auc_fora_da_amostra=round(roc_auc_score(alvo, p), 3), eventos=int(alvo.sum()), taxa=round(alvo.mean(), 4))


def calibracao(d, p, y, n=5):
    q = pd.qcut(p, n, labels=False)
    t = d.assign(q=q, p=p).groupby("q").agg(n=(y, "size"), observado=(y, "mean"), previsto=("p", "mean"))
    hl = (((t.observado - t.previsto) * t.n) ** 2 / (t.n * t.previsto * (1 - t.previsto))).sum()
    return t.assign(observado=(100 * t.observado).round(2), previsto=(100 * t.previsto).round(2)), float(chi2.sf(hl, n - 2))


def grade(d, pt, ph):
    """Tabela 5 do artigo: diferenca de risco de morte/dependencia (heparina - controle), em pontos percentuais."""
    k = d.dropna(subset=["morte_dependencia"]).copy()
    k["qt"], k["qh"] = pd.qcut(pt[k.index], 4, labels=False) + 1, pd.qcut(ph[k.index], 4, labels=False) + 1
    L = []
    for (a, b), g in k.groupby(["qt", "qh"]):
        c, s = g[g.heparina == 1].morte_dependencia, g[g.heparina == 0].morte_dependencia
        dif = 100 * (c.mean() - s.mean()) if len(c) > 20 and len(s) > 20 else np.nan
        ep = 100 * np.sqrt(c.var() / len(c) + s.var() / len(s)) if len(c) > 20 and len(s) > 20 else np.nan
        L.append(dict(q_trombotico=a, q_hemorragico=b, n=len(g), dif_pp=dif, ic_inf=dif - 1.96 * ep, ic_sup=dif + 1.96 * ep))
    return pd.DataFrame(L)


def verossimilhanca(X, y):
    p = Logistica(alpha=1e-6, max_iter=5000).fit(X, y).predict_proba(X)[:, 1]
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def interacao(d, z, trat, y):
    """Teste do artigo: interacao entre (risco trombotico - risco hemorragico) e heparina."""
    k = d.dropna(subset=[y])
    z, t, alvo = z[k.index], k[trat].to_numpy(float), k[y].to_numpy(int)
    z = (z - z.mean()) / z.std()
    base = np.column_stack([z, t])
    lr = 2 * (verossimilhanca(np.column_stack([base, z * t]), alvo) - verossimilhanca(base, alvo))
    return dict(p=round(float(chi2.sf(max(lr, 0), 1)), 4), OR_interacao=round(float(np.exp(
        Logistica(alpha=1e-6, max_iter=5000).fit(np.column_stack([base, z * t]), alvo).coef_[0, -1])), 3))


def por_dose(d, ph):
    """Extensao: hemorragia por quartil de risco previsto, em cada dose (o que 2013 nao reportou)."""
    k = d.assign(q=pd.qcut(ph, 4, labels=False) + 1)
    L = []
    for q, g in k.groupby("q"):
        s = g[g.heparina == 0]
        for nome, col in [("baixa", "dose_baixa"), ("media", "dose_media")]:
            c = g[g[col] == 1]
            for desf in ["hemorragico", "hemorragia_cerebral", "avc_isquemico"]:
                a, b = c[desf].mean(), s[desf].mean()
                ep = np.sqrt(a * (1 - a) / len(c) + b * (1 - b) / len(s))
                L.append(dict(quartil=q, dose=nome, desfecho=desf, n_dose=len(c), n_controle=len(s),
                              dif_por_mil=1000 * (a - b), ic_inf=1000 * (a - b - 1.96 * ep), ic_sup=1000 * (a - b + 1.96 * ep)))
    return pd.DataFrame(L)


if __name__ == "__main__":
    d = carregar()
    pt, it = ajustar(d, VAR_TROMBO, "trombotico")
    ph, ih = ajustar(d, VAR_HEMO, "hemorragico")
    saida = {"n": len(d), "modelo_trombotico": it, "modelo_hemorragico": ih,
             "referencia_2013": {"auc_trombotico_desenvolvimento": 0.60, "auc_hemorragico_desenvolvimento": 0.61,
                                 "n_ist_2013": 18836, "trombotico_2013": 1141, "obs": "composito 2013 inclui IAM; o CSV publico do IST nao traz MI14", "hemorragico_2013": 285}}
    for nome, p, y in [("trombotico", pt, "trombotico"), ("hemorragico", ph, "hemorragico")]:
        t, p_hl = calibracao(d, p, y)
        saida[f"calibracao_{nome}"] = {"tabela": t.to_dict("index"), "p_hosmer_lemeshow": round(p_hl, 3)}
    g = grade(d, pt, ph); g.to_csv("resultados/replicacao_grade_4x4.csv", index=False)
    z = logito(pt) - logito(ph)
    saida["interacao_heparina"] = interacao(d, z, "heparina", "morte_dependencia")
    saida["interacao_dose_media"] = interacao(d[d.dose_baixa == 0], logito(ph[d.dose_baixa == 0].reset_index(drop=True)) * -1,
                                              "dose_media", "hemorragico") if False else None
    k = d[d.dose_baixa == 0].reset_index(drop=True)
    phk = ajustar(k, VAR_HEMO, "hemorragico")[0]
    saida["interacao_dose_media_x_risco_hemorragico"] = interacao(k, logito(phk), "dose_media", "hemorragico")
    kb = d[d.dose_media == 0].reset_index(drop=True)
    pkb = ajustar(kb, VAR_HEMO, "hemorragico")[0]
    saida["interacao_dose_baixa_x_risco_hemorragico"] = interacao(kb, logito(pkb), "dose_baixa", "hemorragico")
    del saida["interacao_dose_media"]
    dose = por_dose(d, ph); dose.to_csv("resultados/replicacao_dose.csv", index=False)
    json.dump(saida, open("resultados/replicacao.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in saida.items() if "calibracao" not in k}, indent=1))
    print("\nGRADE 4x4 (morte/dependencia, heparina - controle, pontos percentuais)")
    print(g.pivot(index="q_trombotico", columns="q_hemorragico", values=["n", "dif_pp"]).round(1).to_string())
    print("\nDOSE x RISCO HEMORRAGICO (por mil)"); print(dose.round(1).to_string())
