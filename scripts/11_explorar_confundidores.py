import pandas as pd
from pathlib import Path
from scipy.stats import chi2_contingency

# ============================================================
# CAMINHOS
# ============================================================

BASE = Path(__file__).resolve().parent.parent
ARQUIVO = BASE / "dados" / "Informações de contato (respostas).xlsx"

df = pd.read_excel(ARQUIVO)

# ============================================================
# VARIÁVEIS PRINCIPAIS
# ============================================================

col_uso = "10. Você já fez uso de medicamentos calmantes ou estimulantes?"

col_estresse = (
    "19. Como você classificaria seu nível de estresse relacionado ao curso?"
)

# Casos completos da análise principal
dados = df[
    df[col_uso].notna() &
    df[col_estresse].notna()
].copy()

# ============================================================
# RECODIFICAÇÕES
# ============================================================

dados["uso"] = dados[col_uso].map({
    "Não (vá para a pergunta 19)": 0,
    "Sim": 1
})

dados["estresse"] = dados[col_estresse].map({
    "Baixo": 1,
    "Moderado": 2,
    "Alto": 3,
    "Muito alto": 4
})

# ============================================================
# POTENCIAIS CONFUNDIDORES
# ============================================================

variaveis = {
    "Faixa etária": "1. Faixa etária",
    "Gênero": "2. Gênero",
    "Trabalho": "6. Você trabalha para custear seus estudos?",
    "Período": "8. Em qual período do curso você está atualmente?"
}

# ============================================================
# FUNÇÃO
# ============================================================

for nome, coluna in variaveis.items():

    print("\n" + "=" * 90)
    print(nome.upper())
    print("=" * 90)

    # --------------------------------------------------------
    # USO DE MEDICAMENTOS
    # --------------------------------------------------------

    resumo_uso = (
        dados
        .groupby(coluna, observed=True)["uso"]
        .agg(["count", "sum", "mean"])
    )

    resumo_uso["percentual_uso"] = (
        resumo_uso["mean"] * 100
    )

    print("\nUso de medicamentos:")
    print(
        resumo_uso[
            ["count", "sum", "percentual_uso"]
        ].round(1)
    )

    # --------------------------------------------------------
    # ESTRESSE
    # --------------------------------------------------------

    resumo_estresse = (
        dados
        .groupby(coluna, observed=True)["estresse"]
        .agg(["count", "mean"])
    )

    print("\nMédia ordinal de estresse:")
    print(resumo_estresse.round(2))

    # --------------------------------------------------------
    # QUI-QUADRADO COM USO
    # --------------------------------------------------------

    tabela = pd.crosstab(
        dados[coluna],
        dados["uso"]
    )

    chi2, p, gl, esperadas = chi2_contingency(tabela)

    print("\nAssociação com uso de medicamentos:")
    print(f"Qui-quadrado = {chi2:.3f}")
    print(f"gl = {gl}")
    print(f"p = {p:.4f}")

    abaixo5 = (esperadas < 5).sum()
    total = esperadas.size

    print(
        f"Células esperadas < 5: "
        f"{abaixo5}/{total} "
        f"({abaixo5 / total * 100:.1f}%)"
    )