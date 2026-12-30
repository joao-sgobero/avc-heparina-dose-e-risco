"""Modelos de risco. Hospitais inteiros ficam no teste; o teste e usado uma unica vez."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer
from limpeza import CATEGORICAS, LIMPO, NUMERICAS, PREDITORES, TRATAMENTOS
from compat import Logistica

X_COLS = PREDITORES + TRATAMENTOS


def modelos():
    ohe = lambda: OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return {
        "logistica": make_pipeline(
            make_column_transformer((SplineTransformer(n_knots=4, degree=3, knots="quantile"), NUMERICAS),
                                    (ohe(), CATEGORICAS), remainder="passthrough"),
            Logistica(alpha=10, max_iter=5000)),
        "boosting": make_pipeline(
            make_column_transformer((ohe(), CATEGORICAS), remainder="passthrough"),
            HistGradientBoostingClassifier(learning_rate=0.03, max_iter=150, max_leaf_nodes=8,
                                           min_samples_leaf=100, l2_regularization=10, random_state=0)),
    }


def ic_auc(y, p, grupos, n=500):
    """IC 95% reamostrando hospitais, nao pacientes."""
    rng, idx = np.random.default_rng(0), [np.flatnonzero(grupos == g) for g in np.unique(grupos)]
    a = []
    for _ in range(n):
        i = np.concatenate([idx[k] for k in rng.integers(len(idx), size=len(idx))])
        if 0 < y[i].sum() < len(i):
            a.append(roc_auc_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5]).round(3).tolist()


def main():
    df, saida = pd.read_csv(LIMPO), {}
    fig, eixos = plt.subplots(1, 2, figsize=(10, 4.5))
    for alvo, ax in zip(["reincidencia_14d", "morte_ou_dependencia_6m"], eixos):
        d = df.dropna(subset=[alvo]).reset_index(drop=True)
        dev, tst = next(GroupShuffleSplit(1, test_size=0.25, random_state=42).split(d, groups=d.hospital))
        D, T = d.iloc[dev], d.iloc[tst]
        assert not set(D.hospital) & set(T.hospital)
        cv = {}
        for nome, m in modelos().items():
            p = cross_val_predict(m, D[X_COLS], D[alvo], groups=D.hospital, cv=GroupKFold(5), method="predict_proba")[:, 1]
            cv[nome] = dict(auc=roc_auc_score(D[alvo], p), log_loss=log_loss(D[alvo], p))
        melhor = min(cv, key=lambda k: cv[k]["log_loss"])  # escolhido SO na validacao cruzada
        m = modelos()[melhor].fit(D[X_COLS], D[alvo])
        y, p = T[alvo].to_numpy().astype(int), m.predict_proba(T[X_COLS])[:, 1]
        base = np.full(len(y), D[alvo].mean())
        top = p >= np.quantile(p, 0.9)
        r = dict(n_dev=len(D), n_teste=len(T), eventos_teste=int(y.sum()), taxa=float(y.mean()), cv=cv, escolhido=melhor,
                 auc=roc_auc_score(y, p), auc_ic95=ic_auc(y, p, T.hospital.to_numpy()), auprc=average_precision_score(y, p),
                 brier=brier_score_loss(y, p), brier_baseline=brier_score_loss(y, base),
                 log_loss=log_loss(y, p), log_loss_baseline=log_loss(y, base), risco_previsto_medio=float(p.mean()),
                 taxa_nos_10pct_maior_risco=float(y[top].mean()), eventos_capturados_top10pct=float(y[top].sum() / y.sum()))
        if alvo == "morte_ou_dependencia_6m":
            r["auc_escore_original"] = roc_auc_score(y, T.escore_original_6m)
        # Generalizacao entre paises: treina sem o pais e testa nele.
        r["auc_por_pais_excluido"] = {}
        for pais in d.pais.value_counts().index[:4]:
            fora = d.pais == pais
            q = modelos()[melhor].fit(d.loc[~fora, X_COLS], d.loc[~fora, alvo]).predict_proba(d.loc[fora, X_COLS])[:, 1]
            r["auc_por_pais_excluido"][pais] = roc_auc_score(d.loc[fora, alvo], q)
        saida[alvo] = r
        obs, prev = calibration_curve(y, p, n_bins=8, strategy="quantile")
        lim = max(obs.max(), prev.max()) * 1.1
        ax.plot([0, lim], [0, lim], "--", color="gray", label="calibração perfeita")
        ax.plot(prev, obs, "o-", label=f"{melhor} (AUC {r['auc']:.2f})")
        ax.set(title={"reincidencia_14d": "Novo AVC em 14 dias", "morte_ou_dependencia_6m": "Morte ou dependência em 6 meses"}[alvo],
               xlabel="Risco previsto", ylabel="Frequência observada", xlim=(0, lim), ylim=(0, lim)); ax.legend()
        if r["brier"] < r["brier_baseline"]:  # so salva modelo que ganha do chute pela taxa media
            joblib.dump(m, f"resultados/modelo_{alvo}.joblib")
    fig.tight_layout(); fig.savefig("resultados/calibracao.png", dpi=130)
    json.dump(saida, open("resultados/metricas.json", "w"), indent=2)
    print(json.dumps(saida, indent=1))


if __name__ == "__main__":
    main()
