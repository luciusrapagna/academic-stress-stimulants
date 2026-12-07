# ============================================================
# 46_figuras_ingles.py
#
# Gera as versões em inglês das duas figuras do manuscrito,
# a partir dos resultados já calculados no script 26
# (tabelas/resultados_finais_estimulantes.xlsx).
#
# Figure 1: prevalência observada (IC 95% de Wilson)
# Figure 2: probabilidade ajustada (padronização marginal)
#
# Não sobrescreve as figuras em português.
# ============================================================

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
ENTRADA = BASE / "tabelas" / "resultados_finais_estimulantes.xlsx"
SAIDA = BASE / "figuras"

ROTULOS = ["Low", "Moderate", "High", "Very high"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
})

observada = pd.read_excel(ENTRADA, sheet_name="Prevalencia_observada").sort_values("estresse_ord")
ajustada = pd.read_excel(ENTRADA, sheet_name="Probabilidades_ajustadas").sort_values("Estresse_ord")


def desenhar(y, li, ls, rotulos_pontos, ylabel, nome, ligar_pontos):
    x = np.arange(len(y))
    erro = np.vstack([np.maximum(y - li, 0.0), np.maximum(ls - y, 0.0)])

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.errorbar(
        x, y, yerr=erro,
        fmt="o-" if ligar_pontos else "o",
        color="#034A8F", ecolor="#034A8F",
        linewidth=1.8, markersize=7, capsize=5,
    )

    # Rótulos à direita do ponto, para não sobrepor a barra de erro
    for xi, yi, texto in zip(x, y, rotulos_pontos):
        ax.annotate(
            texto, (xi, yi),
            # Linha ascendente: rótulo acima e à esquerda, longe da linha
            xytext=(-10, 6) if ligar_pontos else (10, 6),
            textcoords="offset points",
            ha="right" if ligar_pontos else "left", va="bottom", fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(ROTULOS)
    ax.set_xlim(-0.4, len(x) - 0.4)
    ax.set_ylim(0, 60)
    ax.set_xlabel("Perceived academic stress")
    ax.set_ylabel(ylabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.20)

    fig.tight_layout()
    fig.savefig(SAIDA / f"{nome}.png", dpi=600, bbox_inches="tight")
    fig.savefig(SAIDA / f"{nome}.pdf", bbox_inches="tight")
    plt.close(fig)


# Figure 1 - observed
y = observada["Percentual"].to_numpy()
rot = [
    f"{p:.1f}%\n({u}/{n})"
    for p, u, n in zip(y, observada["Usuarios"], observada["N"])
]
desenhar(
    y,
    observada["IC95_inf_pct"].to_numpy(),
    observada["IC95_sup_pct"].to_numpy(),
    rot,
    "Observed proportion with stimulant\nmedication exposure (%)",
    "Figure_1_observed_prevalence_EN",
    ligar_pontos=False,
)

# Figure 2 - adjusted
y = ajustada["Percentual"].to_numpy()
desenhar(
    y,
    ajustada["IC95_inf_pct"].to_numpy(),
    ajustada["IC95_sup_pct"].to_numpy(),
    [f"{p:.1f}%" for p in y],
    "Adjusted probability of stimulant\nmedication exposure (%)",
    "Figure_2_adjusted_probability_EN",
    ligar_pontos=True,
)

print("Figuras salvas em", SAIDA)
