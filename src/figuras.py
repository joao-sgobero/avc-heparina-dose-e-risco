"""Figuras do README. Paleta validada: azul #257de0, laranja #f47230; divergente azul-vermelho com cinza no meio."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

AZUL, LARANJA, TEXTO, SUAVE = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXTO,
                     "text.color": TEXTO, "xtick.color": SUAVE, "ytick.color": SUAVE, "axes.titlesize": 11})


def sem_moldura(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def figura_dose():
    d = pd.read_csv("resultados/dose_por_risco.csv")
    d = d[d.quartil != "Q4-Q1"].assign(quartil=lambda x: x.quartil.astype(int))
    fig, eixos = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    paineis = [("hemorragia cerebral", "Hemorragia cerebral"), ("hemorragia grave (cerebral ou fora)", "Hemorragia grave (qualquer local)")]
    for ax, (desf, titulo) in zip(eixos, paineis):
        for nome, cor, desloc, rotulo in [("media vs nenhuma", LARANJA, .07, "Dose média"), ("baixa vs nenhuma", AZUL, -.07, "Dose baixa")]:
            g = d[(d.comparacao == nome) & (d.desfecho == desf)].sort_values("quartil")
            x = g.quartil + desloc
            ax.errorbar(x, g.dif_por_mil, yerr=[g.dif_por_mil - g.ic_inf, g.ic_sup - g.dif_por_mil],
                        fmt="o-", color=cor, lw=2, ms=8, capsize=4, label=rotulo, zorder=3,
                        markeredgecolor="white", markeredgewidth=2)
        ax.axhline(0, color=SUAVE, lw=1, ls="--", zorder=1)
        ax.set(title=titulo, xlabel="Quartil de risco hemorrágico previsto", xticks=[1, 2, 3, 4],
               xticklabels=["1\nmenor", "2", "3", "4\nmaior"])
        sem_moldura(ax)
    eixos[0].set_ylabel("Eventos a mais por mil pacientes\n(vs. nenhuma heparina)")
    eixos[0].legend(frameon=False, loc="upper left")
    fig.suptitle("O dano da heparina cresce com o risco do paciente, mas só na dose média", y=1.0, fontsize=12.5, x=.02, ha="left")
    fig.tight_layout(); fig.savefig("resultados/fig_dose_por_risco.png", dpi=160, bbox_inches="tight")


def figura_grade():
    if not Path("resultados/replicacao_grade_4x4.csv").exists():
        print("sem replicacao_grade_4x4.csv: rode src/replicacao.py antes"); return
    g = pd.read_csv("resultados/replicacao_grade_4x4.csv")
    m = g.pivot(index="q_trombotico", columns="q_hemorragico", values="dif_pp")
    n = g.pivot(index="q_trombotico", columns="q_hemorragico", values="n")
    cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#9dc8f7", "#efefef", "#f3a0a0", "#dc3c3d"])
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(m, cmap=cmap, vmin=-8, vmax=8)
    for i in range(4):
        for j in range(4):
            v, q = m.iloc[i, j], n.iloc[i, j]
            ax.text(j, i - .12, "s/d" if pd.isna(v) else f"{v:+.1f}", ha="center", va="center", fontsize=10.5, color=TEXTO)
            ax.text(j, i + .22, f"n={int(q)}", ha="center", va="center", fontsize=7.5, color=SUAVE)
    ax.set(xticks=range(4), yticks=range(4), xticklabels=["1", "2", "3", "4"], yticklabels=["1", "2", "3", "4"],
           xlabel="Quartil de risco hemorrágico", ylabel="Quartil de risco trombótico",
           title="Morte ou dependência: heparina menos controle\n(pontos percentuais): nenhum padrão, como em 2013")
    ax.set_xticks(np.arange(-.5, 4), minor=True); ax.set_yticks(np.arange(-.5, 4), minor=True)
    ax.grid(which="minor", color="white", lw=2.5); ax.tick_params(which="minor", length=0)
    fig.colorbar(im, ax=ax, shrink=.75, label="melhor com heparina ←   → pior")
    fig.tight_layout(); fig.savefig("resultados/fig_replicacao_grade.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    figura_dose(); figura_grade(); print("ok")
