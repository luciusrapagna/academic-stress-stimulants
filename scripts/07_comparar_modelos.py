import pandas as pd
from pathlib import Path
from scipy.stats import chi2
import statsmodels.formula.api as smf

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

dados = df[[col_uso, col_estresse]].dropna().copy()

dados["uso_binario"] = dados[col_uso].map({
    "Não (vá para a pergunta 19)": 0,
    "Sim": 1
})

dados["estresse"] = dados[col_estresse]

dados["estresse_ordinal"] = dados["estresse"].map({
    "Baixo": 1,
    "Moderado": 2,
    "Alto": 3,
    "Muito alto": 4
})

# ============================================================
# MODELO 1 — TENDÊNCIA ORDINAL
# ============================================================

modelo_ordinal = smf.logit(
    "uso_binario ~ estresse_ordinal",
    data=dados
).fit(disp=False)

# ============================================================
# MODELO 2 — ESTRESSE CATEGÓRICO
# ============================================================

modelo_categorico = smf.logit(
    'uso_binario ~ C(estresse, Treatment(reference="Baixo"))',
    data=dados
).fit(disp=False)

# ============================================================
# COMPARAÇÃO
# ============================================================

LR = 2 * (
    modelo_categorico.llf -
    modelo_ordinal.llf
)

gl = (
    modelo_categorico.df_model -
    modelo_ordinal.df_model
)

p = chi2.sf(LR, gl)

# ============================================================
# RESULTADOS
# ============================================================

print("\n" + "=" * 70)
print("COMPARAÇÃO DOS MODELOS")
print("=" * 70)

print("\nMODELO ORDINAL")
print(f"Log-likelihood = {modelo_ordinal.llf:.4f}")
print(f"AIC = {modelo_ordinal.aic:.4f}")
print(f"BIC = {modelo_ordinal.bic:.4f}")

print("\nMODELO CATEGÓRICO")
print(f"Log-likelihood = {modelo_categorico.llf:.4f}")
print(f"AIC = {modelo_categorico.aic:.4f}")
print(f"BIC = {modelo_categorico.bic:.4f}")

print("\n" + "=" * 70)
print("TESTE DA RAZÃO DE VEROSSIMILHANÇAS")
print("=" * 70)

print(f"LR = {LR:.4f}")
print(f"Graus de liberdade = {int(gl)}")
print(f"p-valor = {p:.4f}")

# ============================================================
# INTERPRETAÇÃO
# ============================================================

print("\n" + "=" * 70)
print("INTERPRETAÇÃO")
print("=" * 70)

if p < 0.05:
    print(
        "O modelo categórico apresenta melhora significativa "
        "em relação ao modelo ordinal."
    )
    print(
        "A hipótese de tendência linear simples deve ser "
        "considerada com cautela."
    )
else:
    print(
        "O modelo categórico NÃO apresenta melhora significativa "
        "em relação ao modelo ordinal."
    )
    print(
        "Não há evidência de desvio importante da tendência ordinal."
    )
    print(
        "O modelo ordinal é mais parcimonioso para representar "
        "a associação entre estresse e uso."
    )