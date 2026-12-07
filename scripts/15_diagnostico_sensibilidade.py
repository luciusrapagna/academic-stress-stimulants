import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
ARQUIVO = BASE / "dados" / "Informações de contato (respostas).xlsx"

df = pd.read_excel(ARQUIVO)

col_uso = "10. Você já fez uso de medicamentos calmantes ou estimulantes?"
col_estresse = "19. Como você classificaria seu nível de estresse relacionado ao curso?"
col_idade = "1. Faixa etária"
col_genero = "2. Gênero"
col_trabalho = "6. Você trabalha para custear seus estudos?"
col_periodo = "8. Em qual período do curso você está atualmente?"
col_curso = "7. Qual é o seu curso de graduação?"

dados = df[
    df[col_uso].notna() &
    df[col_estresse].notna()
].copy()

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

dados["periodo_num"] = pd.to_numeric(dados[col_periodo], errors="coerce")

def agrupar_periodo(x):
    if 1 <= x <= 3:
        return "1º–3º"
    elif 4 <= x <= 6:
        return "4º–6º"
    elif 7 <= x <= 10:
        return "7º–10º"
    return np.nan

dados["periodo_grupo"] = dados["periodo_num"].apply(agrupar_periodo)

formula = (
    'uso ~ estresse + '
    'C(idade_grupo, Treatment(reference="18–20")) + '
    f'C(Q("{col_genero}"), Treatment(reference="Masculino")) + '
    f'C(Q("{col_trabalho}"), Treatment(reference="Não")) + '
    'C(periodo_grupo, Treatment(reference="1º–3º"))'
)

# ============================================================
# 1. MODELO PRINCIPAL
# ============================================================

modelo = smf.logit(formula, data=dados).fit(disp=False)

print("\n" + "=" * 90)
print("1. MODELO PRINCIPAL")
print("=" * 90)

beta = modelo.params["estresse"]
ci = modelo.conf_int().loc["estresse"]

print(f"N = {int(modelo.nobs)}")
print(f"OR estresse = {np.exp(beta):.3f}")
print(f"IC95% = {np.exp(ci[0]):.3f} – {np.exp(ci[1]):.3f}")
print(f"p = {modelo.pvalues['estresse']:.4f}")

# ============================================================
# 2. MULTICOLINEARIDADE - VIF
# ============================================================

print("\n" + "=" * 90)
print("2. MULTICOLINEARIDADE - VIF")
print("=" * 90)

X = pd.DataFrame(
    modelo.model.exog,
    columns=modelo.model.exog_names
)

vif = pd.DataFrame({
    "Variável": X.columns,
    "VIF": [
        variance_inflation_factor(X.values, i)
        for i in range(X.shape[1])
    ]
})

print(vif.round(3).to_string(index=False))

# ============================================================
# 3. RESÍDUOS E OBSERVAÇÕES ATÍPICAS
# ============================================================

print("\n" + "=" * 90)
print("3. RESÍDUOS")
print("=" * 90)

resid = modelo.resid_dev

print(f"Maior resíduo deviance absoluto: {np.max(np.abs(resid)):.3f}")
print(f"N com |resíduo| > 2: {(np.abs(resid) > 2).sum()}")
print(f"N com |resíduo| > 3: {(np.abs(resid) > 3).sum()}")

# ============================================================
# 4. SENSIBILIDADE - EXCLUIR CURSOS NÃO CLASSIFICÁVEIS
# ============================================================

problematicos = ["9500", "Ensino medio completo", "3"]

dados_sens = dados[
    ~dados[col_curso]
    .astype(str)
    .str.strip()
    .isin(problematicos)
].copy()

modelo_sens = smf.logit(
    formula,
    data=dados_sens
).fit(disp=False)

beta_sens = modelo_sens.params["estresse"]
ci_sens = modelo_sens.conf_int().loc["estresse"]

print("\n" + "=" * 90)
print("4. ANÁLISE DE SENSIBILIDADE")
print("Exclusão dos 3 registros com curso não classificável")
print("=" * 90)

print(f"N = {int(modelo_sens.nobs)}")
print(f"OR estresse = {np.exp(beta_sens):.3f}")
print(
    f"IC95% = "
    f"{np.exp(ci_sens[0]):.3f} – "
    f"{np.exp(ci_sens[1]):.3f}"
)
print(f"p = {modelo_sens.pvalues['estresse']:.4f}")

# ============================================================
# 5. COMPARAÇÃO
# ============================================================

or_principal = np.exp(beta)
or_sens = np.exp(beta_sens)

mudanca = ((or_sens - or_principal) / or_principal) * 100

print("\n" + "=" * 90)
print("5. COMPARAÇÃO")
print("=" * 90)

print(f"OR principal:     {or_principal:.3f}")
print(f"OR sensibilidade: {or_sens:.3f}")
print(f"Mudança relativa: {mudanca:+.2f}%")