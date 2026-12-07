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
# VARIÁVEIS
# ============================================================

col_uso = "10. Você já fez uso de medicamentos calmantes ou estimulantes?"

col_estresse = (
    "19. Como você classificaria seu nível de estresse relacionado ao curso?"
)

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
# DESFECHO
# ============================================================

dados["uso"] = dados[col_uso].map({
    "Não (vá para a pergunta 19)": 0,
    "Sim": 1
})

# ============================================================
# ESTRESSE ORDINAL
# ============================================================

dados["estresse"] = dados[col_estresse].map({
    "Baixo": 1,
    "Moderado": 2,
    "Alto": 3,
    "Muito alto": 4
})

# ============================================================
# IDADE AGRUPADA
# ============================================================

dados["idade_grupo"] = dados[col_idade].map({
    "18 - 20": "18–20",
    "21 - 30": "21–30",
    "31 - 40": "31 ou mais",
    "41 - 50": "31 ou mais",
    "Acima dos 51": "31 ou mais"
})

# ============================================================
# PERÍODO AGRUPADO
# ============================================================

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

    return np.nan

dados["periodo_grupo"] = (
    dados["periodo_num"]
    .apply(agrupar_periodo)
)

# ============================================================
# MODELOS
# ============================================================

formulas = {

    "Modelo 1 - Bruto":
        "uso ~ estresse",

    "Modelo 2 - Idade + gênero":
        'uso ~ estresse + '
        'C(idade_grupo, Treatment(reference="18–20")) + '
        f'C(Q("{col_genero}"), Treatment(reference="Masculino"))',

    "Modelo 3 - + Trabalho":
        'uso ~ estresse + '
        'C(idade_grupo, Treatment(reference="18–20")) + '
        f'C(Q("{col_genero}"), Treatment(reference="Masculino")) + '
        f'C(Q("{col_trabalho}"), Treatment(reference="Não"))',

    "Modelo 4 - + Período":
        'uso ~ estresse + '
        'C(idade_grupo, Treatment(reference="18–20")) + '
        f'C(Q("{col_genero}"), Treatment(reference="Masculino")) + '
        f'C(Q("{col_trabalho}"), Treatment(reference="Não")) + '
        'C(periodo_grupo, Treatment(reference="1º–3º"))'
}

# ============================================================
# EXECUÇÃO
# ============================================================

resultados = []

for nome, formula in formulas.items():

    modelo = smf.logit(
        formula,
        data=dados
    ).fit(disp=False)

    beta = modelo.params["estresse"]
    erro = modelo.bse["estresse"]
    p = modelo.pvalues["estresse"]

    OR = np.exp(beta)

    IC_inf = np.exp(beta - 1.96 * erro)
    IC_sup = np.exp(beta + 1.96 * erro)

    resultados.append({
        "Modelo": nome,
        "N": int(modelo.nobs),
        "OR_estresse": OR,
        "IC95_inf": IC_inf,
        "IC95_sup": IC_sup,
        "p": p,
        "AIC": modelo.aic
    })

# ============================================================
# TABELA FINAL
# ============================================================

resultado = pd.DataFrame(resultados)

print("\n" + "=" * 90)
print("EFEITO DO ESTRESSE NOS MODELOS LOGÍSTICOS")
print("=" * 90)

print(
    resultado.to_string(
        index=False,
        formatters={
            "OR_estresse": "{:.3f}".format,
            "IC95_inf": "{:.3f}".format,
            "IC95_sup": "{:.3f}".format,
            "p": "{:.4f}".format,
            "AIC": "{:.2f}".format
        }
    )
)

# ============================================================
# VARIAÇÃO DO OR EM RELAÇÃO AO MODELO BRUTO
# ============================================================

OR_bruto = resultado.loc[0, "OR_estresse"]

print("\n" + "=" * 90)
print("MUDANÇA NO OR DO ESTRESSE EM RELAÇÃO AO MODELO BRUTO")
print("=" * 90)

for _, linha in resultado.iterrows():

    mudanca = (
        (linha["OR_estresse"] - OR_bruto)
        / OR_bruto
        * 100
    )

    print(
        f'{linha["Modelo"]}: '
        f'OR = {linha["OR_estresse"]:.3f} | '
        f'mudança = {mudanca:+.1f}%'
    )