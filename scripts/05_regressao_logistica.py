import pandas as pd
import numpy as np
import statsmodels.api as sm
from pathlib import Path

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
# CASOS COMPLETOS
# ============================================================

dados = df[[col_uso, col_estresse]].dropna().copy()

# Desfecho binário:
# Não = 0
# Sim = 1

dados["uso_binario"] = dados[col_uso].map({
    "Não (vá para a pergunta 19)": 0,
    "Sim": 1
})

# ============================================================
# ESTRESSE COMO VARIÁVEL ORDINAL
# ============================================================

mapa_estresse = {
    "Baixo": 1,
    "Moderado": 2,
    "Alto": 3,
    "Muito alto": 4
}

dados["estresse_ordinal"] = dados[col_estresse].map(mapa_estresse)

# ============================================================
# CONFERÊNCIA
# ============================================================

print("\n" + "=" * 70)
print("CODIFICAÇÃO DAS VARIÁVEIS")
print("=" * 70)

print("\nUso:")
print(dados["uso_binario"].value_counts().sort_index())

print("\nEstresse:")
print(
    dados[["estresse_ordinal", col_estresse]]
    .drop_duplicates()
    .sort_values("estresse_ordinal")
    .to_string(index=False)
)

# ============================================================
# REGRESSÃO LOGÍSTICA
# ============================================================

X = sm.add_constant(dados["estresse_ordinal"])
y = dados["uso_binario"]

modelo = sm.Logit(y, X).fit(disp=False)

print("\n" + "=" * 70)
print("REGRESSÃO LOGÍSTICA")
print("=" * 70)

print(modelo.summary())

# ============================================================
# ODDS RATIO
# ============================================================

beta = modelo.params["estresse_ordinal"]
erro = modelo.bse["estresse_ordinal"]
p = modelo.pvalues["estresse_ordinal"]

OR = np.exp(beta)

IC_inf = np.exp(beta - 1.96 * erro)
IC_sup = np.exp(beta + 1.96 * erro)

print("\n" + "=" * 70)
print("EFEITO DO AUMENTO DE UM NÍVEL DE ESTRESSE")
print("=" * 70)

print(f"Beta = {beta:.4f}")
print(f"Erro-padrão = {erro:.4f}")
print(f"Odds Ratio = {OR:.3f}")
print(f"IC95% = {IC_inf:.3f} a {IC_sup:.3f}")
print(f"p-valor = {p:.4f}")

# ============================================================
# INTERPRETAÇÃO
# ============================================================

print("\n" + "=" * 70)
print("INTERPRETAÇÃO")
print("=" * 70)

aumento = (OR - 1) * 100

print(
    f"A cada aumento de um nível na escala de estresse, "
    f"a chance (odds) de relatar uso de medicamentos "
    f"é multiplicada por {OR:.2f}."
)

print(
    f"Isso corresponde a uma variação aproximada de "
    f"{aumento:.1f}% nas odds de uso."
)

if p < 0.05:
    print("A tendência é estatisticamente significativa (p < 0,05).")
else:
    print("A tendência não é estatisticamente significativa (p >= 0,05).")