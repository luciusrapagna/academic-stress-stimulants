import pandas as pd
from pathlib import Path

# ============================================================
# CAMINHOS
# ============================================================

BASE = Path(__file__).resolve().parent.parent
ARQUIVO = BASE / "dados" / "Informações de contato (respostas).xlsx"

# ============================================================
# LEITURA
# ============================================================

df = pd.read_excel(ARQUIVO)

col_uso = "10. Você já fez uso de medicamentos calmantes ou estimulantes?"

col_estresse = (
    "19. Como você classificaria seu nível de estresse relacionado ao curso?"
)

# ============================================================
# SELEÇÃO DOS CASOS COMPLETOS
# ============================================================

dados = df[[col_uso, col_estresse]].dropna().copy()

# Padronizar a variável de uso
dados["uso"] = dados[col_uso].replace({
    "Não (vá para a pergunta 19)": "Não",
    "Sim": "Sim"
})

# Ordem conceitual do estresse
ordem_estresse = [
    "Baixo",
    "Moderado",
    "Alto",
    "Muito alto"
]

dados["estresse"] = pd.Categorical(
    dados[col_estresse],
    categories=ordem_estresse,
    ordered=True
)

# ============================================================
# TABELA DE CONTINGÊNCIA - FREQUÊNCIAS
# ============================================================

tabela_n = pd.crosstab(
    dados["estresse"],
    dados["uso"]
)

tabela_n = tabela_n.reindex(ordem_estresse)

print("\n" + "=" * 70)
print("ESTRESSE × USO DE MEDICAMENTOS — FREQUÊNCIAS")
print("=" * 70)

print(tabela_n)

# ============================================================
# PERCENTUAIS DENTRO DE CADA NÍVEL DE ESTRESSE
# ============================================================

tabela_pct = pd.crosstab(
    dados["estresse"],
    dados["uso"],
    normalize="index"
) * 100

tabela_pct = tabela_pct.reindex(ordem_estresse)

print("\n" + "=" * 70)
print("ESTRESSE × USO DE MEDICAMENTOS — % POR NÍVEL DE ESTRESSE")
print("=" * 70)

print(tabela_pct.round(1))

# ============================================================
# RESUMO DA PROPORÇÃO DE USO
# ============================================================

print("\n" + "=" * 70)
print("PROPORÇÃO QUE RELATOU USO")
print("=" * 70)

for nivel in ordem_estresse:

    grupo = dados[dados["estresse"] == nivel]

    n = len(grupo)
    n_uso = (grupo["uso"] == "Sim").sum()

    percentual = (n_uso / n * 100) if n > 0 else float("nan")

    print(
        f"{nivel:12s}: "
        f"{n_uso:2d}/{n:2d} estudantes "
        f"({percentual:.1f}%)"
    )