import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# CONFIGURAÇÕES
# ============================================================

BASE = Path(__file__).resolve().parent.parent

ARQUIVO = (
    BASE
    / "dados"
    / "Informações de contato (respostas).xlsx"
)

PASTA_FIGURAS = BASE / "figuras"

PASTA_FIGURAS.mkdir(
    parents=True,
    exist_ok=True
)

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "axes.linewidth": 0.8
})


# ============================================================
# CARREGAR DADOS
# ============================================================

df = pd.read_excel(ARQUIVO)


col_uso = (
    "10. Você já fez uso de medicamentos calmantes "
    "ou estimulantes?"
)

col_estresse = (
    "19. Como você classificaria seu nível de "
    "estresse relacionado ao curso?"
)


dados = df[
    df[col_uso].notna()
    & df[col_estresse].notna()
].copy()


dados["uso"] = dados[col_uso].map({
    "Não (vá para a pergunta 19)": 0,
    "Sim": 1
})


ordem = [
    "Baixo",
    "Moderado",
    "Alto",
    "Muito alto"
]


# ============================================================
# FUNÇÃO PARA IC95% DE WILSON
# ============================================================

def wilson(k, n, z=1.96):

    p = k / n

    denom = 1 + z**2 / n

    centro = (
        p + z**2 / (2 * n)
    ) / denom

    margem = (
        z
        * np.sqrt(
            p * (1 - p) / n
            + z**2 / (4 * n**2)
        )
        / denom
    )

    return (
        centro - margem,
        centro + margem
    )


# ============================================================
# RESUMO POR ESTRESSE
# ============================================================

linhas = []

for nivel in ordem:

    sub = dados[
        dados[col_estresse] == nivel
    ]

    n = len(sub)

    usuarios = int(
        sub["uso"].sum()
    )

    nao_usuarios = (
        n - usuarios
    )

    prop = (
        usuarios / n
    )

    ic_inf, ic_sup = wilson(
        usuarios,
        n
    )

    linhas.append({
        "Estresse": nivel,
        "n": n,
        "Usuarios": usuarios,
        "Nao_usuarios": nao_usuarios,
        "Proporcao": prop,
        "IC_inf": ic_inf,
        "IC_sup": ic_sup
    })


resumo = pd.DataFrame(linhas)


print("\nResumo utilizado nas figuras:")
print(resumo)


# ============================================================
# FIGURA 1
# PROPORÇÃO OBSERVADA + IC95%
# ============================================================

x = np.arange(
    len(resumo)
)

y = (
    resumo["Proporcao"]
    * 100
)

erro_inf = (
    resumo["Proporcao"]
    - resumo["IC_inf"]
) * 100

erro_sup = (
    resumo["IC_sup"]
    - resumo["Proporcao"]
) * 100


fig, ax = plt.subplots(
    figsize=(7.2, 5.4)
)


barras = ax.bar(
    x,
    y,
    width=0.62,
    edgecolor="black",
    linewidth=0.8
)


ax.errorbar(
    x,
    y,
    yerr=[
        erro_inf,
        erro_sup
    ],
    fmt="none",
    capsize=4,
    linewidth=1.1
)


# Valores acima das barras

for i, valor in enumerate(y):

    ax.text(
        i,
        valor + erro_sup.iloc[i] + 2,
        f"{valor:.1f}%",
        ha="center",
        va="bottom",
        fontsize=9
    )


# n abaixo dos valores

for i, linha in resumo.iterrows():

    ax.text(
        i,
        2,
        f'n={linha["n"]}',
        ha="center",
        va="bottom",
        fontsize=8
    )


ax.set_xticks(x)

ax.set_xticklabels(
    ordem
)

ax.set_xlabel(
    "Nível de estresse acadêmico percebido"
)

ax.set_ylabel(
    "Uso autorreferido de medicamentos (%)"
)

ax.set_ylim(
    0,
    85
)


# Apenas linhas horizontais discretas

ax.yaxis.grid(
    True,
    linestyle="--",
    linewidth=0.5,
    alpha=0.3
)

ax.set_axisbelow(True)


# Remover bordas superiores e direita

ax.spines["top"].set_visible(False)

ax.spines["right"].set_visible(False)


plt.tight_layout()


saida_png = (
    PASTA_FIGURAS
    / "Figura_1_uso_por_estresse.png"
)

saida_tiff = (
    PASTA_FIGURAS
    / "Figura_1_uso_por_estresse.tiff"
)

saida_pdf = (
    PASTA_FIGURAS
    / "Figura_1_uso_por_estresse.pdf"
)


plt.savefig(
    saida_png,
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    saida_tiff,
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    saida_pdf,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# FIGURA 2
# BARRAS EMPILHADAS 100%
# ============================================================

sim = (
    resumo["Usuarios"]
    / resumo["n"]
    * 100
)

nao = (
    resumo["Nao_usuarios"]
    / resumo["n"]
    * 100
)


fig, ax = plt.subplots(
    figsize=(7.2, 5.4)
)


ax.bar(
    x,
    nao,
    width=0.62,
    label="Não"
)

ax.bar(
    x,
    sim,
    width=0.62,
    bottom=nao,
    label="Sim"
)


# Rótulos internos

for i in range(
    len(resumo)
):

    ax.text(
        i,
        nao.iloc[i] / 2,
        f"{nao.iloc[i]:.1f}%",
        ha="center",
        va="center",
        fontsize=9
    )

    ax.text(
        i,
        nao.iloc[i]
        + sim.iloc[i] / 2,
        f"{sim.iloc[i]:.1f}%",
        ha="center",
        va="center",
        fontsize=9
    )


ax.set_xticks(x)

ax.set_xticklabels(
    ordem
)

ax.set_xlabel(
    "Nível de estresse acadêmico percebido"
)

ax.set_ylabel(
    "Participantes (%)"
)

ax.set_ylim(
    0,
    100
)

ax.legend(
    title="Uso de medicamentos",
    frameon=False,
    loc="upper left",
    bbox_to_anchor=(1.01, 1)
)


ax.spines["top"].set_visible(False)

ax.spines["right"].set_visible(False)


plt.tight_layout()


saida2_png = (
    PASTA_FIGURAS
    / "Figura_2_distribuicao_uso_estresse.png"
)

saida2_tiff = (
    PASTA_FIGURAS
    / "Figura_2_distribuicao_uso_estresse.tiff"
)

saida2_pdf = (
    PASTA_FIGURAS
    / "Figura_2_distribuicao_uso_estresse.pdf"
)


plt.savefig(
    saida2_png,
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    saida2_tiff,
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    saida2_pdf,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# FINAL
# ============================================================

print("\nFiguras geradas com sucesso.")

print("\nFigura 1:")
print(saida_png)

print("\nFigura 2:")
print(saida2_png)