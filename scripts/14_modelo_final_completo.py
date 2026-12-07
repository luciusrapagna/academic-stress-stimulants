import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from pathlib import Path

# ============================================================
# CAMINHOS
# ============================================================

BASE = Path(__file__).resolve().parent.parent
ARQUIVO = BASE / "dados" / "Informações de contato (respostas).xlsx"

df = pd.read_excel(ARQUIVO)

# ============================================================
# NOMES DAS COLUNAS
# ============================================================

col_uso = "10. Você já fez uso de medicamentos calmantes ou estimulantes?"
col_estresse = "19. Como você classificaria seu nível de estresse relacionado ao curso?"
col_idade = "1. Faixa etária"
col_genero = "2. Gênero"
col_trabalho = "6. Você trabalha para custear seus estudos?"
col_periodo = "8. Em qual período do curso você está atualmente?"

# ============================================================
# AMOSTRA
# ============================================================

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

dados["idade_grupo"] = dados[col_idade].map({
    "18 - 20": "18–20",
    "21 - 30": "21–30",
    "31 - 40": "31 ou mais",
    "41 - 50": "31 ou mais",
    "Acima dos 51": "31 ou mais"
})

dados["periodo_num"] = pd.to_numeric(
    dados[col_periodo],
    errors="coerce"
)

def agrupar_periodo(x):

    if 1 <= x <= 3:
        return "1º–3º"
    elif 4 <= x <= 6:
        return "4º–6º"
    elif 7 <= x <= 10:
        return "7º–10º"
    else:
        return np.nan

dados["periodo_grupo"] = dados["periodo_num"].apply(
    agrupar_periodo
)

# ============================================================
# MODELO FINAL
# ============================================================

formula = (
    'uso ~ estresse + '
    'C(idade_grupo, Treatment(reference="18–20")) + '
    f'C(Q("{col_genero}"), Treatment(reference="Masculino")) + '
    f'C(Q("{col_trabalho}"), Treatment(reference="Não")) + '
    'C(periodo_grupo, Treatment(reference="1º–3º"))'
)

modelo = smf.logit(
    formula,
    data=dados
).fit(disp=False)

# ============================================================
# RESULTADO COMPLETO
# ============================================================

print("\n" + "=" * 100)
print("MODELO LOGÍSTICO MULTIVARIÁVEL FINAL")
print("=" * 100)

print(modelo.summary())

# ============================================================
# OR, IC95% E P
# ============================================================

params = modelo.params
conf = modelo.conf_int()

resultado = pd.DataFrame({
    "Beta": params,
    "OR": np.exp(params),
    "IC95_inf": np.exp(conf[0]),
    "IC95_sup": np.exp(conf[1]),
    "p": modelo.pvalues
})

print("\n" + "=" * 100)
print("ODDS RATIOS AJUSTADOS")
print("=" * 100)

print(
    resultado.to_string(
        formatters={
            "Beta": "{:.3f}".format,
            "OR": "{:.3f}".format,
            "IC95_inf": "{:.3f}".format,
            "IC95_sup": "{:.3f}".format,
            "p": "{:.4f}".format
        }
    )
)

# ============================================================
# INFORMAÇÕES DO MODELO
# ============================================================

print("\n" + "=" * 100)
print("INFORMAÇÕES DO MODELO")
print("=" * 100)

print(f"N = {int(modelo.nobs)}")
print(f"Log-likelihood = {modelo.llf:.3f}")
print(f"AIC = {modelo.aic:.3f}")
print(f"BIC = {modelo.bic:.3f}")
print(f"Pseudo R² de McFadden = {modelo.prsquared:.4f}")
print(f"p global do modelo = {modelo.llr_pvalue:.4f}")