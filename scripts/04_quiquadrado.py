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
# VARIÁVEIS
# ============================================================

col_uso = "10. Você já fez uso de medicamentos calmantes ou estimulantes?"

col_estresse = (
    "19. Como você classificaria seu nível de estresse relacionado ao curso?"
)

# ============================================================
# PREPARAÇÃO
# ============================================================

dados = df[[col_uso, col_estresse]].dropna().copy()

dados["uso"] = dados[col_uso].replace({
    "Não (vá para a pergunta 19)": "Não",
    "Sim": "Sim"
})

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
# TABELA DE CONTINGÊNCIA
# ============================================================

tabela = pd.crosstab(
    dados["estresse"],
    dados["uso"]
).reindex(ordem_estresse)

print("\n" + "=" * 70)
print("TABELA OBSERVADA")
print("=" * 70)

print(tabela)

# ============================================================
# TESTE QUI-QUADRADO
# ============================================================

chi2, p, gl, esperadas = chi2_contingency(tabela)

print("\n" + "=" * 70)
print("TESTE QUI-QUADRADO DE PEARSON")
print("=" * 70)

print(f"Qui-quadrado = {chi2:.4f}")
print(f"Graus de liberdade = {gl}")
print(f"p-valor = {p:.4f}")

# ============================================================
# FREQUÊNCIAS ESPERADAS
# ============================================================

esperadas_df = pd.DataFrame(
    esperadas,
    index=tabela.index,
    columns=tabela.columns
)

print("\n" + "=" * 70)
print("FREQUÊNCIAS ESPERADAS")
print("=" * 70)

print(esperadas_df.round(2))

# ============================================================
# VERIFICAÇÃO DOS PRESSUPOSTOS
# ============================================================

total_celulas = esperadas.size
abaixo_5 = (esperadas < 5).sum()
abaixo_1 = (esperadas < 1).sum()

percentual_abaixo_5 = abaixo_5 / total_celulas * 100

print("\n" + "=" * 70)
print("PRESSUPOSTOS DO QUI-QUADRADO")
print("=" * 70)

print(f"Número de células: {total_celulas}")
print(f"Células com frequência esperada < 5: {abaixo_5}")
print(f"Percentual de células < 5: {percentual_abaixo_5:.1f}%")
print(f"Células com frequência esperada < 1: {abaixo_1}")

if abaixo_1 == 0 and percentual_abaixo_5 <= 20:
    print("\nPressuposto das frequências esperadas: ADEQUADO.")
else:
    print("\nATENÇÃO: pressuposto das frequências esperadas comprometido.")

# ============================================================
# INTERPRETAÇÃO AUTOMÁTICA SIMPLES
# ============================================================

print("\n" + "=" * 70)
print("DECISÃO PELO QUI-QUADRADO")
print("=" * 70)

alpha = 0.05

if p < alpha:
    print("p < 0,05: evidência de associação entre as variáveis.")
else:
    print("p >= 0,05: o teste global não detectou associação")
    print("estatisticamente significativa ao nível de 5%.")