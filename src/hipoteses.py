"""Hipoteses definidas antes de rodar. Efeitos (H1-H5, H8, H9): Holm; no IST, tambem precisam repetir a direcao
nos 25% de hospitais separados. Modelos (H6, H7): avaliados nesses hospitais. H10 e exploratoria (vista antes)."""
import sys
import numpy as np
import pandas as pd
from scipy.stats import chi2, fisher_exact, norm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RepeatedKFold, cross_val_predict
from limpeza import LIMPO, PREDITORES
from treinar import X_COLS, ic_auc, modelos
from compat import Logistica

logit = lambda p: np.log(p / (1 - p))


def coef(X, y):
    return Logistica(alpha=1e-6, max_iter=3000).fit(X, y).coef_[0, -1]


def efeito(d, X, y, n=200):
    """log-OR da ULTIMA coluna de X; erro-padrao por bootstrap de hospitais; replica nos hospitais separados."""
    X = X.to_numpy(float); X = np.column_stack([(X[:, :-1] - X[:, :-1].mean(0)) / X[:, :-1].std(0), X[:, -1]]) if X.shape[1] > 1 else X
    y = d[y].to_numpy(int); g = d.hospital.to_numpy(); rng = np.random.default_rng(0)
    idx = [np.flatnonzero(g == h) for h in np.unique(g)]
    b = coef(X, y); B = []
    for _ in range(n):
        i = np.concatenate([idx[k] for k in rng.integers(len(idx), size=len(idx))])
        B.append(coef(X[i], y[i]))
    ep = np.std(B); t = d.teste.to_numpy()
    return dict(OR=np.exp(b), ic_inf=np.exp(b - 1.96 * ep), ic_sup=np.exp(b + 1.96 * ep), p=2 * norm.sf(abs(b / ep)),
                OR_desenvolvimento=np.exp(coef(X[~t], y[~t])), OR_hospitais_separados=np.exp(coef(X[t], y[t])))


def ist():
    d = pd.read_csv(LIMPO)
    _, te = next(GroupShuffleSplit(1, test_size=0.25, random_state=42).split(d, groups=d.hospital))
    d["teste"] = False; d.loc[te, "teste"] = True
    d["heparina"] = d.heparina_baixa | d.heparina_media
    d["fa"] = d.fibrilacao_atrial.eq("sim").astype(int); d["homem"] = d.sexo.eq("M").astype(int)
    d["alerta"] = d.consciencia.eq("alerta").astype(int); d["tacs"] = d.subtipo.eq("TACS").astype(int)
    d["algum_avc_14d"] = d.reincidencia_14d | d.avc_hemorragico_14d
    s = d.dropna(subset=["morte_ou_dependencia_6m"]).copy()  # risco basal previsto sem usar o proprio hospital
    s["risco"] = logit(cross_val_predict(modelos()["logistica"], s[PREDITORES], s.morte_ou_dependencia_6m, groups=s.hospital,
                                         cv=GroupKFold(5), method="predict_proba")[:, 1])
    fa = d[d.fibrilacao_atrial != "desconhecido"].copy(); fa["int"] = fa.fa * fa.heparina
    s["int"] = (s.risco - s.risco.mean()) * s.aspirina
    dose = d[(d.fase_piloto == 0) & (d.heparina == 1)]
    base = ["idade", "homem", "alerta", "tacs", "pressao_sistolica", "aspirina", "heparina"]
    E = {"H1 fibrilacao atrial aumenta reincidencia": efeito(fa, fa[base + ["fa"]], "reincidencia_14d"),
         "H2 reincidencia piora desfecho de 6 meses": efeito(s, s[["risco", "reincidencia_14d"]], "morte_ou_dependencia_6m"),
         "H3 heparina media sangra mais que baixa (cerebro)": efeito(dose, dose[["heparina_media"]], "avc_hemorragico_14d"),
         "H4 heparina ajuda mais quem tem FA (qualquer AVC)": efeito(fa, fa[["fa", "heparina", "int"]], "algum_avc_14d"),
         "H5 efeito da aspirina muda com risco basal": efeito(s, s[["risco", "aspirina", "int"]], "morte_ou_dependencia_6m")}
    M = {}
    for h, y in {"H6 prever AVC hemorragico": "avc_hemorragico_14d", "H7 prever morte em 14 dias": "morte_14d"}.items():
        k = d.dropna(subset=[y]); D, T = k[~k.teste], k[k.teste]
        p = modelos()["logistica"].fit(D[X_COLS], D[y]).predict_proba(T[X_COLS])[:, 1]; yt = T[y].to_numpy(int)
        M[h] = dict(eventos=int(yt.sum()), auc=roc_auc_score(yt, p), ic95=ic_auc(yt, p, T.hospital.to_numpy()),
                    log_loss=log_loss(yt, p), log_loss_media=log_loss(yt, np.full(len(yt), D[y].mean())))
    return E, M


def isles():
    d = pd.read_csv("resultados/medidas_imagem.csv")
    clin, img = ["idade", "homem", "nihss"], ["dist_linha_media_mm", "altura_mm", "circulacao_posterior", "n_focos"]
    d[clin + img] = d[clin + img].fillna(d[clin + img].median())
    d[clin + img] = (d[clin + img] - d[clin + img].mean()) / d[clin + img].std()
    y = d.log_lesao.to_numpy(); sq = lambda X: ((y - LinearRegression().fit(X, y).predict(X)) ** 2).sum()
    A, B = d[clin].to_numpy(), d[clin + img].to_numpy(); obs = sq(A) - sq(B)
    rng = np.random.default_rng(0); perm = []
    for _ in range(3000):  # permuta o bloco de imagem entre pacientes
        perm.append(sq(A) - sq(np.column_stack([A, d[img].to_numpy()[rng.permutation(len(d))]])))
    r2 = {}
    for n, X in {"clinico": A, "clinico+local": B}.items():
        q = np.zeros(len(y))
        for tr, te in RepeatedKFold(n_splits=5, n_repeats=40, random_state=0).split(X):
            q[te] += LinearRegression().fit(X[tr], y[tr]).predict(X[te]) / 40
        r2[n] = 1 - ((y - q) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    k = d.dropna(subset=["mrs_3m"]); r = (k.mrs_3m > 2).to_numpy(int)
    def ll(X):
        p = Logistica(alpha=1e-6, max_iter=3000).fit(X, r).predict_proba(X)[:, 1]
        return -log_loss(r, p, normalize=False)
    lr = 2 * (ll(k[clin + ["log_lesao"]].to_numpy()) - ll(k[clin].to_numpy()))
    ca = k.vaso.eq("carotida").to_numpy()
    f = fisher_exact([[r[ca].sum(), (1 - r[ca]).sum()], [r[~ca].sum(), (1 - r[~ca]).sum()]])
    return {"H8 local da obstrucao explica tamanho da lesao": dict(p=(1 + np.sum(np.array(perm) >= obs)) / 3001, r2_clinico=r2["clinico"], r2_com_local=r2["clinico+local"]),
            "H9 tamanho da lesao acrescenta ao clinico": dict(p=chi2.sf(lr, 1), OR=np.exp(coef(k[clin + ["log_lesao"]].to_numpy(), r)))}, \
           {"H10 obstrucao na carotida = pior desfecho (exploratoria)": dict(OR=f.statistic, p=f.pvalue, n_carotida=int(ca.sum()))}


if __name__ == "__main__":
    parte = sys.argv[1]
    if parte == "ist":
        e, m = ist(); pd.DataFrame(e).T.to_csv("resultados/_h_ist.csv"); print(pd.DataFrame(m).T.to_string()); pd.DataFrame(m).T.to_csv("resultados/hipoteses_modelos.csv")
    elif parte == "isles":
        e, x = isles(); pd.DataFrame(e).T.to_csv("resultados/_h_isles.csv"); print(x)
    else:
        t = pd.concat([pd.read_csv(f"resultados/_h_{k}.csv", index_col=0) for k in ["ist", "isles"]])
        o = t.p.sort_values(); t["p_holm"] = (o * np.arange(len(o), 0, -1)).cummax().clip(upper=1)
        t.to_csv("resultados/hipoteses.csv"); print(t.round(4).to_string())
