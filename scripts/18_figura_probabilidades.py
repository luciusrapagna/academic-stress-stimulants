import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# CAMINHOS
# ============================================================

BASE = Path(__file__).resolve().parent.parent

ARQUIVO = (
    BASE
    / "tabelas"
    / "probabilidades_ajustadas_estresse.csv"
)

PASTA_FIGURAS = BASE / "figuras"

PASTA_FIGURAS.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# DADOS
# ============================================================

df = pd.read_csv(ARQUIVO)

ordem = [
    "Baixo",
    "Moderado",
    "Alto",
    "Muito alto"
]

df["Estresse"] = pd.Categorical(
    df["Estresse"],
    categories=ordem,
    ordered=True
)

df = (
    df.sort_values("Estresse")
    .reset_index(drop=True)
)

# ============================================================
# ERROS PARA IC95%
# ============================================================

erro_inf = (
    df["Ajustado_pct"]
    - df["IC95_inf"]
)

erro_sup = (
    df["IC95_sup"]
    - df["Ajustado_pct"]
)

# ============================================================
# FIGURA
# ============================================================

fig, ax = plt.subplots(
    figsize=(8, 5.5)
)

x = range(len(df))

# Probabilidades ajustadas + IC95%

ax.errorbar(
    x,
    df["Ajustado_pct"],
    yerr=[
        erro_inf,
        erro_sup
    ],
    fmt="o-",
    capsize=5,
    linewidth=1.8,
    markersize=7,
    label="Probabilidade ajustada (IC95%)"
)

# Valores observados

ax.scatter(
    x,
    df["Observado_pct"],
    marker="s",
    s=45,
    label="Proporção observada"
)

# ============================================================
# RÓTULOS DAS PROBABILIDADES AJUSTADAS
# ============================================================

for i, linha in df.iterrows():

    ax.annotate(
        f'{linha["Ajustado_pct"]:.1f}%',
        (
            i,
            linha["Ajustado_pct"]
        ),
        xytext=(8, 5),
        textcoords="offset points",
        fontsize=9
    )

# ============================================================
# EIXOS
# ============================================================

ax.set_xticks(
    list(x)
)

ax.set_xticklabels(
    df["Estresse"]
)

ax.set_xlabel(
    "Nível de estresse acadêmico percebido"
)

ax.set_ylabel(
    "Uso de calmantes ou estimulantes (%)"
)

ax.set_ylim(
    0,
    80
)

ax.grid(
    axis="y",
    alpha=0.25
)

ax.legend(
    frameon=False
)

# ============================================================
# NOTA ESTATÍSTICA
# ============================================================

texto = (
    "OR ajustado por incremento de categoria = 1,52 "
    "(IC95% 1,01–2,28; p=0,044)\n"
    "Ajustado por idade, gênero, trabalho e período acadêmico."
)

ax.text(
    0.02,
    0.97,
    texto,
    transform=ax.transAxes,
    va="top",
    fontsize=9
)

# ============================================================
# FINALIZAÇÃO
# ============================================================

plt.tight_layout()

png = (
    PASTA_FIGURAS
    / "figura_probabilidade_estresse_medicamentos.png"
)

pdf = (
    PASTA_FIGURAS
    / "figura_probabilidade_estresse_medicamentos.pdf"
)

plt.savefig(
    png,
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    pdf,
    bbox_inches="tight"
)

plt.close()

print("\nFigura salva em:")
print(png)

print("\nVersão vetorial/PDF:")
print(pdf)