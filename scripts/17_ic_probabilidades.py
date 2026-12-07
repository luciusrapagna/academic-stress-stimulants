import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

from pathlib import Path
from patsy import dmatrix


# ============================================================
# 1. CAMINHOS
# ============================================================

BASE = Path(__file__).resolve().parent.parent

ARQUIVO = (
    BASE
    / "dados"
    / "Informações de contato (respostas).xlsx"
)

df = pd.read_excel(ARQUIVO)


# ============================================================
# 2. NOMES DAS VARIÁVEIS
# ============================================================

col_uso = (
    "10. Você já fez uso de medicamentos calmantes "
    "ou estimulantes?"
)

col_estresse = (
    "19. Como você classificaria seu nível de "
    "estresse relacionado ao curso?"
)

col_idade = "1. Faixa etária"

col_genero = "2. Gênero"

col_trabalho = (
    "6. Você trabalha para custear seus estudos?"
)

col_periodo = (
    "8. Em qual período do curso você está atualmente?"
)


# ============================================================
# 3. AMOSTRA ANALÍTICA
# ============================================================

dados = df[
    df[col_uso].notna()
    & df[col_estresse].notna()
].copy()


# ============================================================
# 4. RECODIFICAÇÃO DO DESFECHO
# ============================================================

dados["uso"] = dados[col_uso].map({
    "Não (vá para a pergunta 19)": 0,
    "Sim": 1
})


# ============================================================
# 5. ESTRESSE ORDINAL
# ============================================================

dados["estresse"] = dados[col_estresse].map({
    "Baixo": 1,
    "Moderado": 2,
    "Alto": 3,
    "Muito alto": 4
})


# ============================================================
# 6. IDADE AGRUPADA
# ============================================================

dados["idade_grupo"] = dados[col_idade].map({
    "18 - 20": "18–20",
    "21 - 30": "21–30",
    "31 - 40": "31 ou mais",
    "41 - 50": "31 ou mais",
    "Acima dos 51": "31 ou mais"
})


# ============================================================
# 7. PERÍODO AGRUPADO
# ============================================================

dados["periodo_num"] = pd.to_numeric(
    dados[col_periodo],
    errors="coerce"
)


def agrupar_periodo(x):

    if pd.isna(x):
        return np.nan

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
# 8. VERIFICAÇÃO DOS DADOS
# ============================================================

variaveis_modelo = [
    "uso",
    "estresse",
    "idade_grupo",
    col_genero,
    col_trabalho,
    "periodo_grupo"
]

print("\n" + "=" * 95)
print("VERIFICAÇÃO DOS DADOS")
print("=" * 95)

print(f"N inicial da análise = {len(dados)}")

print("\nDados ausentes nas variáveis do modelo:")

for variavel in variaveis_modelo:

    print(
        f"{variavel}: "
        f"{dados[variavel].isna().sum()}"
    )


# ============================================================
# 9. MODELO LOGÍSTICO FINAL
# ============================================================

formula = (
    'uso ~ estresse + '
    'C(idade_grupo, Treatment(reference="18–20")) + '
    f'C(Q("{col_genero}"), '
    'Treatment(reference="Masculino")) + '
    f'C(Q("{col_trabalho}"), '
    'Treatment(reference="Não")) + '
    'C(periodo_grupo, '
    'Treatment(reference="1º–3º"))'
)

modelo = smf.logit(
    formula,
    data=dados
).fit(disp=False)


# ============================================================
# 10. VERIFICAÇÃO DO MODELO
# ============================================================

print("\n" + "=" * 95)
print("MODELO UTILIZADO PARA PADRONIZAÇÃO")
print("=" * 95)

print(f"N = {int(modelo.nobs)}")

beta_estresse = modelo.params["estresse"]

ci_estresse = (
    modelo.conf_int()
    .loc["estresse"]
)

or_estresse = np.exp(
    beta_estresse
)

or_ic_inf = np.exp(
    ci_estresse.iloc[0]
)

or_ic_sup = np.exp(
    ci_estresse.iloc[1]
)

p_estresse = (
    modelo.pvalues["estresse"]
)

print(
    f"OR ajustado do estresse = "
    f"{or_estresse:.3f}"
)

print(
    f"IC95% = "
    f"{or_ic_inf:.3f} – "
    f"{or_ic_sup:.3f}"
)

print(
    f"p = "
    f"{p_estresse:.4f}"
)


# ============================================================
# 11. PREPARAR MATRIZ DE DESENHO
# ============================================================

# Parte direita da mesma fórmula utilizada no modelo.
# Será usada para construir as matrizes das previsões.

formula_X = (
    'estresse + '
    'C(idade_grupo, Treatment(reference="18–20")) + '
    f'C(Q("{col_genero}"), '
    'Treatment(reference="Masculino")) + '
    f'C(Q("{col_trabalho}"), '
    'Treatment(reference="Não")) + '
    'C(periodo_grupo, '
    'Treatment(reference="1º–3º"))'
)


# ============================================================
# 12. SIMULAÇÃO PARAMÉTRICA
# ============================================================

np.random.seed(12345)

n_sim = 10000

beta = (
    modelo.params
    .values
)

cov = (
    modelo.cov_params()
    .values
)

beta_sim = (
    np.random.multivariate_normal(
        mean=beta,
        cov=cov,
        size=n_sim
    )
)


# ============================================================
# 13. NÍVEIS DE ESTRESSE
# ============================================================

niveis = {
    1: "Baixo",
    2: "Moderado",
    3: "Alto",
    4: "Muito alto"
}

resultados = {}

simulacoes = {}


# ============================================================
# 14. PROBABILIDADES MARGINAIS AJUSTADAS
# ============================================================

for valor, nome in niveis.items():

    temp = dados.copy()

    # Todos os participantes recebem temporariamente
    # o mesmo nível de estresse.
    #
    # As demais características individuais permanecem
    # exatamente como observadas.

    temp["estresse"] = valor

    # --------------------------------------------------------
    # Construir matriz de desenho
    # --------------------------------------------------------

    X = dmatrix(
        formula_X,
        temp,
        return_type="dataframe"
    )

    # Garantir exatamente a mesma ordem das colunas
    # utilizada no modelo original.

    X = X[
        modelo.model.exog_names
    ]

    X = np.asarray(X)

    # --------------------------------------------------------
    # Estimativa pontual
    # --------------------------------------------------------

    eta = (
        X @ beta
    )

    prob = (
        1
        / (
            1
            + np.exp(-eta)
        )
    )

    prob_media = (
        prob.mean()
    )

    # --------------------------------------------------------
    # Simulações para IC95%
    # --------------------------------------------------------

    eta_sim = (
        X
        @ beta_sim.T
    )

    prob_sim = (
        1
        / (
            1
            + np.exp(-eta_sim)
        )
    )

    prob_media_sim = (
        prob_sim.mean(
            axis=0
        )
    )

    simulacoes[nome] = (
        prob_media_sim
    )

    ic_inf = np.percentile(
        prob_media_sim,
        2.5
    )

    ic_sup = np.percentile(
        prob_media_sim,
        97.5
    )

    # --------------------------------------------------------
    # Dados observados
    # --------------------------------------------------------

    mascara = (
        dados[col_estresse]
        == nome
    )

    n = int(
        mascara.sum()
    )

    usuarios = int(
        dados.loc[
            mascara,
            "uso"
        ].sum()
    )

    observado = (
        dados.loc[
            mascara,
            "uso"
        ].mean()
    )

    resultados[nome] = {
        "n": n,
        "usuarios": usuarios,
        "observado": observado,
        "ajustado": prob_media,
        "ic_inf": ic_inf,
        "ic_sup": ic_sup
    }


# ============================================================
# 15. CRIAR TABELA
# ============================================================

linhas = []

for nome in niveis.values():

    r = resultados[nome]

    linhas.append({
        "Estresse": nome,
        "n": r["n"],
        "Usuarios": r["usuarios"],
        "Observado_pct":
            r["observado"] * 100,
        "Ajustado_pct":
            r["ajustado"] * 100,
        "IC95_inf":
            r["ic_inf"] * 100,
        "IC95_sup":
            r["ic_sup"] * 100
    })


resultado = pd.DataFrame(
    linhas
)


# ============================================================
# 16. MOSTRAR TABELA
# ============================================================

print("\n" + "=" * 95)

print(
    "PROBABILIDADES MARGINAIS AJUSTADAS "
    "COM IC95%"
)

print("=" * 95)

print(
    resultado.to_string(
        index=False,
        formatters={
            "Observado_pct":
                "{:.1f}%".format,
            "Ajustado_pct":
                "{:.1f}%".format,
            "IC95_inf":
                "{:.1f}%".format,
            "IC95_sup":
                "{:.1f}%".format
        }
    )
)


# ============================================================
# 17. CONTRASTE MUITO ALTO − BAIXO
# ============================================================

dif_sim = (
    simulacoes["Muito alto"]
    - simulacoes["Baixo"]
)

dif_pontual = (
    resultados["Muito alto"]["ajustado"]
    - resultados["Baixo"]["ajustado"]
)

dif_ic_inf = np.percentile(
    dif_sim,
    2.5
)

dif_ic_sup = np.percentile(
    dif_sim,
    97.5
)


# ============================================================
# 18. MOSTRAR CONTRASTE
# ============================================================

print("\n" + "=" * 95)

print(
    "CONTRASTE AJUSTADO: "
    "MUITO ALTO − BAIXO"
)

print("=" * 95)

print(
    f"Baixo: "
    f'{resultados["Baixo"]["ajustado"] * 100:.1f}% '
    f'(IC95% '
    f'{resultados["Baixo"]["ic_inf"] * 100:.1f}% – '
    f'{resultados["Baixo"]["ic_sup"] * 100:.1f}%)'
)

print(
    f"Muito alto: "
    f'{resultados["Muito alto"]["ajustado"] * 100:.1f}% '
    f'(IC95% '
    f'{resultados["Muito alto"]["ic_inf"] * 100:.1f}% – '
    f'{resultados["Muito alto"]["ic_sup"] * 100:.1f}%)'
)

print(
    f"Diferença ajustada = "
    f"{dif_pontual * 100:.1f} "
    f"pontos percentuais"
)

print(
    f"IC95% da diferença = "
    f"{dif_ic_inf * 100:.1f} a "
    f"{dif_ic_sup * 100:.1f} "
    f"pontos percentuais"
)


# ============================================================
# 19. PROBABILIDADE DE O CONTRASTE SER > 0
# ============================================================

prop_positiva = (
    dif_sim > 0
).mean()

print(
    f"Proporção das simulações com "
    f"diferença > 0 = "
    f"{prop_positiva * 100:.1f}%"
)


# ============================================================
# 20. SALVAR TABELA
# ============================================================

PASTA_TABELAS = (
    BASE
    / "tabelas"
)

PASTA_TABELAS.mkdir(
    parents=True,
    exist_ok=True
)

saida = (
    PASTA_TABELAS
    / "probabilidades_ajustadas_estresse.csv"
)

resultado.to_csv(
    saida,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 21. FINALIZAÇÃO
# ============================================================

print("\n" + "=" * 95)
print("ARQUIVO SALVO")
print("=" * 95)

print(saida)