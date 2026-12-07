import pandas as pd
import numpy as np
from pathlib import Path

from scipy.stats import spearmanr
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.formula.api as smf


# ============================================================
# 1. CAMINHOS
# ============================================================

BASE = Path(__file__).resolve().parent.parent

ARQUIVO = (
    BASE
    / "dados"
    / "banco_analitico_expandido.xlsx"
)

SAIDA = (
    BASE
    / "tabelas"
    / "validacao_modelo_estimulantes.xlsx"
)


# ============================================================
# 2. LEITURA
# ============================================================

df = pd.read_excel(
    ARQUIVO,
    sheet_name="Banco_analitico"
)


# ============================================================
# 3. RECONSTRUIR DESFECHO
#
# Q10 é soberana para elegibilidade.
#
# Q10 = Não -> 0
# Q10 = Sim + estimulante -> 1
# Q10 = Sim + sem estimulante -> 0
# Q10 ausente -> NaN
# ============================================================

df["uso_estimulante_medicamentoso"] = np.select(
    [
        df["uso_medicamento"].isna(),

        df["uso_medicamento"] == 0,

        (
            (df["uso_medicamento"] == 1)
            &
            (df["classe_estimulante"] == 1)
        ),

        (
            (df["uso_medicamento"] == 1)
            &
            (df["classe_estimulante"] != 1)
        )
    ],
    [
        np.nan,
        0,
        1,
        0
    ],
    default=np.nan
)


analise = df[
    df["uso_estimulante_medicamentoso"].notna()
].copy()


print("\n" + "=" * 115)
print("VALIDAÇÃO DO MODELO DE USO DE ESTIMULANTES")
print("=" * 115)

print(f"\nN analítico: {len(analise)}")

eventos = int(
    analise[
        "uso_estimulante_medicamentoso"
    ].sum()
)

print(
    f"Usuários de estimulantes: "
    f"{eventos}/{len(analise)} "
    f"({eventos / len(analise) * 100:.1f}%)"
)


# ============================================================
# 4. CORRELAÇÃO ENTRE ESTRESSE E PRESSÃO
#
# Como são variáveis ordinais, usamos Spearman.
# ============================================================

dados_corr = analise[
    [
        "estresse_ord",
        "pressao_ord"
    ]
].dropna()


rho, p_corr = spearmanr(
    dados_corr["estresse_ord"],
    dados_corr["pressao_ord"]
)


print("\n" + "=" * 115)
print("CORRELAÇÃO ENTRE ESTRESSE E PRESSÃO ACADÊMICA")
print("=" * 115)

print(f"N = {len(dados_corr)}")
print(f"Spearman rho = {rho:.3f}")
print(f"p = {p_corr:.4f}")


if abs(rho) < 0.30:
    interpretacao_corr = "correlação fraca"

elif abs(rho) < 0.50:
    interpretacao_corr = "correlação moderada"

elif abs(rho) < 0.70:
    interpretacao_corr = "correlação moderada a forte"

else:
    interpretacao_corr = "correlação forte"


print(
    f"Interpretação descritiva: "
    f"{interpretacao_corr}"
)


# ============================================================
# 5. VIF
#
# Verifica multicolinearidade entre:
# estresse
# pressão
# sono <4h
# ============================================================

dados_vif = analise[
    [
        "estresse_ord",
        "pressao_ord",
        "sono_menos_4h"
    ]
].dropna().copy()


X = dados_vif.astype(float).copy()

X.insert(
    0,
    "Intercept",
    1.0
)


vif_resultados = []


for i, coluna in enumerate(X.columns):

    if coluna == "Intercept":
        continue

    vif = variance_inflation_factor(
        X.values,
        i
    )

    vif_resultados.append({
        "Variavel": coluna,
        "VIF": vif
    })


vif_df = pd.DataFrame(
    vif_resultados
)


print("\n" + "=" * 115)
print("VIF")
print("=" * 115)

print(
    vif_df.to_string(
        index=False,
        formatters={
            "VIF": "{:.3f}".format
        }
    )
)


# ============================================================
# 6. MODELOS CANDIDATOS
#
# A = somente estresse
# B = estresse + sono <4h
# C = estresse + pressão
# D = estresse + pressão + sono <4h
#
# D corresponde ao M3B do Script 24.
# ============================================================

mA = smf.logit(
    """
    uso_estimulante_medicamentoso
    ~ estresse_ord
    """,
    data=analise
).fit(disp=False)


mB = smf.logit(
    """
    uso_estimulante_medicamentoso
    ~ estresse_ord
    + sono_menos_4h
    """,
    data=analise
).fit(disp=False)


mC = smf.logit(
    """
    uso_estimulante_medicamentoso
    ~ estresse_ord
    + pressao_ord
    """,
    data=analise
).fit(disp=False)


mD = smf.logit(
    """
    uso_estimulante_medicamentoso
    ~ estresse_ord
    + pressao_ord
    + sono_menos_4h
    """,
    data=analise
).fit(disp=False)


# ============================================================
# 7. EXTRAÇÃO DOS MODELOS
# ============================================================

def extrair_modelo(modelo, nome):

    ci = modelo.conf_int()

    linhas = []

    for var in modelo.params.index:

        linhas.append({
            "Modelo": nome,
            "Variavel": var,
            "Beta": modelo.params[var],
            "SE": modelo.bse[var],
            "OR": np.exp(
                modelo.params[var]
            ),
            "IC95_inf": np.exp(
                ci.loc[var, 0]
            ),
            "IC95_sup": np.exp(
                ci.loc[var, 1]
            ),
            "p": modelo.pvalues[var],
            "N": int(modelo.nobs),
            "AIC": modelo.aic,
            "BIC": modelo.bic,
            "Pseudo_R2": modelo.prsquared,
            "p_global": modelo.llr_pvalue
        })

    return pd.DataFrame(linhas)


modelos = [
    (
        "A - estresse",
        mA
    ),

    (
        "B - estresse + sono <4h",
        mB
    ),

    (
        "C - estresse + pressão",
        mC
    ),

    (
        "D - estresse + pressão + sono <4h",
        mD
    )
]


resultado_modelos = pd.concat(
    [
        extrair_modelo(
            modelo,
            nome
        )
        for nome, modelo in modelos
    ],
    ignore_index=True
)


# ============================================================
# 8. IMPRIMIR MODELOS
# ============================================================

print("\n" + "=" * 115)
print("MODELOS CANDIDATOS")
print("=" * 115)


for nome, modelo in modelos:

    print("\n" + "-" * 115)
    print(nome)
    print("-" * 115)

    temp = extrair_modelo(
        modelo,
        nome
    )

    print(
        temp[
            [
                "Variavel",
                "OR",
                "IC95_inf",
                "IC95_sup",
                "p"
            ]
        ].to_string(
            index=False,
            formatters={
                "OR": "{:.3f}".format,
                "IC95_inf": "{:.3f}".format,
                "IC95_sup": "{:.3f}".format,
                "p": "{:.4f}".format
            }
        )
    )

    print(
        f"\nN = {int(modelo.nobs)}"
    )

    print(
        f"AIC = {modelo.aic:.2f}"
    )

    print(
        f"BIC = {modelo.bic:.2f}"
    )

    print(
        f"Pseudo-R² = "
        f"{modelo.prsquared:.4f}"
    )

    print(
        f"p global = "
        f"{modelo.llr_pvalue:.4f}"
    )


# ============================================================
# 9. TABELA DE COMPARAÇÃO
# ============================================================

comparacao = []


for nome, modelo in modelos:

    ci_estresse = modelo.conf_int().loc[
        "estresse_ord"
    ]

    comparacao.append({
        "Modelo": nome,

        "N":
            int(modelo.nobs),

        "Parametros":
            len(modelo.params) - 1,

        "AIC":
            modelo.aic,

        "BIC":
            modelo.bic,

        "Pseudo_R2":
            modelo.prsquared,

        "p_global":
            modelo.llr_pvalue,

        "OR_estresse":
            np.exp(
                modelo.params[
                    "estresse_ord"
                ]
            ),

        "IC95_estresse_inf":
            np.exp(
                ci_estresse.iloc[0]
            ),

        "IC95_estresse_sup":
            np.exp(
                ci_estresse.iloc[1]
            ),

        "p_estresse":
            modelo.pvalues[
                "estresse_ord"
            ]
    })


comparacao = pd.DataFrame(
    comparacao
)


print("\n" + "=" * 115)
print("COMPARAÇÃO DOS MODELOS")
print("=" * 115)

print(
    comparacao.to_string(
        index=False,
        formatters={
            "AIC": "{:.2f}".format,
            "BIC": "{:.2f}".format,
            "Pseudo_R2": "{:.4f}".format,
            "p_global": "{:.4f}".format,
            "OR_estresse": "{:.3f}".format,
            "IC95_estresse_inf": "{:.3f}".format,
            "IC95_estresse_sup": "{:.3f}".format,
            "p_estresse": "{:.4f}".format
        }
    )
)


# ============================================================
# 10. MUDANÇA NA OR DO ESTRESSE
#
# Avalia quanto a OR muda em relação ao modelo bruto.
# ============================================================

or_bruta = np.exp(
    mA.params[
        "estresse_ord"
    ]
)


mudanca_or = []


for nome, modelo in modelos:

    or_ajustada = np.exp(
        modelo.params[
            "estresse_ord"
        ]
    )

    mudanca_pct = (
        (
            or_ajustada
            - or_bruta
        )
        / or_bruta
        * 100
    )

    mudanca_or.append({
        "Modelo": nome,
        "OR_estresse": or_ajustada,
        "Mudanca_percentual_vs_bruto":
            mudanca_pct
    })


mudanca_or = pd.DataFrame(
    mudanca_or
)


print("\n" + "=" * 115)
print("ESTABILIDADE DA OR DO ESTRESSE")
print("=" * 115)

print(
    mudanca_or.to_string(
        index=False,
        formatters={
            "OR_estresse":
                "{:.3f}".format,

            "Mudanca_percentual_vs_bruto":
                "{:+.1f}%".format
        }
    )
)


# ============================================================
# 11. MODELO PRINCIPAL
#
# Mantemos provisoriamente o modelo D para produzir
# probabilidades ajustadas.
#
# A escolha final será feita pela comparação acima,
# considerando parcimônia, AIC/BIC e plausibilidade.
# ============================================================

modelo_final = mD


# ============================================================
# 12. PROBABILIDADES MARGINAIS
#
# Precisamos agora do IC95%.
#
# Usaremos simulação paramétrica a partir da matriz
# de covariância dos coeficientes.
#
# Seed fixa para reprodutibilidade.
# ============================================================

base_pred = analise[
    [
        "uso_estimulante_medicamentoso",
        "estresse_ord",
        "pressao_ord",
        "sono_menos_4h"
    ]
].dropna().copy()


rng = np.random.default_rng(
    20261005
)


n_sim = 5000


beta_hat = (
    modelo_final.params
    .values
)


cov_beta = (
    modelo_final.cov_params()
    .values
)


beta_sim = rng.multivariate_normal(
    mean=beta_hat,
    cov=cov_beta,
    size=n_sim
)


# ============================================================
# 13. FUNÇÃO LOGÍSTICA
# ============================================================

def logistic(x):

    return (
        1
        /
        (
            1
            +
            np.exp(-x)
        )
    )


# ============================================================
# 14. PROBABILIDADES AJUSTADAS + IC95%
#
# Para cada nível de estresse:
#
# - atribuímos o mesmo nível a todos;
# - preservamos pressão e sono observados;
# - calculamos a média das probabilidades;
# - simulamos a incerteza dos coeficientes.
# ============================================================

probabilidades = []


for nivel in [1, 2, 3, 4]:

    temp = base_pred.copy()

    temp[
        "estresse_ord"
    ] = nivel

    # Ordem das colunas precisa acompanhar:
    # Intercept
    # estresse_ord
    # pressao_ord
    # sono_menos_4h

    X_pred = np.column_stack([
        np.ones(len(temp)),
        temp["estresse_ord"].values,
        temp["pressao_ord"].values,
        temp["sono_menos_4h"].values
    ])


    # Estimativa pontual
    linear = (
        X_pred
        @ beta_hat
    )

    prob_individual = logistic(
        linear
    )

    prob_media = (
        prob_individual.mean()
    )


    # Simulações
    #
    # X_pred: n x p
    # beta_sim.T: p x 5000
    #
    # Resultado:
    # n participantes x 5000 simulações

    linear_sim = (
        X_pred
        @ beta_sim.T
    )

    prob_sim = logistic(
        linear_sim
    )

    medias_sim = (
        prob_sim.mean(
            axis=0
        )
    )


    li = np.quantile(
        medias_sim,
        0.025
    )

    ls = np.quantile(
        medias_sim,
        0.975
    )


    probabilidades.append({
        "Estresse_ord":
            nivel,

        "Probabilidade":
            prob_media,

        "IC95_inf":
            li,

        "IC95_sup":
            ls
    })


probabilidades = pd.DataFrame(
    probabilidades
)


rotulos = {
    1: "Baixo",
    2: "Moderado",
    3: "Alto",
    4: "Muito alto"
}


probabilidades[
    "Estresse"
] = (
    probabilidades[
        "Estresse_ord"
    ].map(
        rotulos
    )
)


print("\n" + "=" * 115)
print("PROBABILIDADES MARGINAIS AJUSTADAS + IC95%")
print("=" * 115)


for _, row in probabilidades.iterrows():

    print(
        f"{row['Estresse']:12s}: "
        f"{row['Probabilidade'] * 100:.1f}% "
        f"(IC95% "
        f"{row['IC95_inf'] * 100:.1f}–"
        f"{row['IC95_sup'] * 100:.1f}%)"
    )


# ============================================================
# 15. DIFERENÇA MUITO ALTO × BAIXO
#
# Calculamos diferença absoluta de probabilidade.
# ============================================================

def probabilidades_simuladas_nivel(
    nivel
):

    temp = base_pred.copy()

    temp[
        "estresse_ord"
    ] = nivel

    X_pred = np.column_stack([
        np.ones(len(temp)),
        temp["estresse_ord"].values,
        temp["pressao_ord"].values,
        temp["sono_menos_4h"].values
    ])

    linear_sim = (
        X_pred
        @ beta_sim.T
    )

    prob_sim = logistic(
        linear_sim
    )

    return prob_sim.mean(
        axis=0
    )


sim_baixo = (
    probabilidades_simuladas_nivel(
        1
    )
)

sim_muito_alto = (
    probabilidades_simuladas_nivel(
        4
    )
)


dif_sim = (
    sim_muito_alto
    - sim_baixo
)


dif_pontual = (
    probabilidades.loc[
        probabilidades[
            "Estresse_ord"
        ] == 4,
        "Probabilidade"
    ].iloc[0]
    -
    probabilidades.loc[
        probabilidades[
            "Estresse_ord"
        ] == 1,
        "Probabilidade"
    ].iloc[0]
)


dif_li = np.quantile(
    dif_sim,
    0.025
)

dif_ls = np.quantile(
    dif_sim,
    0.975
)


print("\n" + "=" * 115)
print("CONTRASTE AJUSTADO: MUITO ALTO × BAIXO")
print("=" * 115)

print(
    f"Diferença absoluta = "
    f"{dif_pontual * 100:.1f} pontos percentuais"
)

print(
    f"IC95% = "
    f"{dif_li * 100:.1f} a "
    f"{dif_ls * 100:.1f} pontos percentuais"
)


# ============================================================
# 16. SENSIBILIDADE:
# EXCLUIR ESTRESSE BAIXO
#
# O grupo baixo tem somente 7 participantes
# e nenhum evento.
#
# Vamos verificar se a tendência permanece entre:
# moderado, alto e muito alto.
#
# Reescalamos:
# moderado = 1
# alto = 2
# muito alto = 3
# ============================================================

sens = analise[
    analise[
        "estresse_ord"
    ] >= 2
].copy()


sens[
    "estresse_sens"
] = (
    sens[
        "estresse_ord"
    ]
    - 1
)


modelo_sens = smf.logit(
    """
    uso_estimulante_medicamentoso
    ~ estresse_sens
    + pressao_ord
    + sono_menos_4h
    """,
    data=sens
).fit(disp=False)


ci_sens = (
    modelo_sens
    .conf_int()
    .loc[
        "estresse_sens"
    ]
)


OR_sens = np.exp(
    modelo_sens.params[
        "estresse_sens"
    ]
)


LI_sens = np.exp(
    ci_sens.iloc[0]
)


LS_sens = np.exp(
    ci_sens.iloc[1]
)


p_sens = (
    modelo_sens
    .pvalues[
        "estresse_sens"
    ]
)


print("\n" + "=" * 115)
print("ANÁLISE DE SENSIBILIDADE: EXCLUINDO ESTRESSE BAIXO")
print("=" * 115)

print(
    f"N = {int(modelo_sens.nobs)}"
)

print(
    f"OR por incremento de estresse = "
    f"{OR_sens:.3f}"
)

print(
    f"IC95% = "
    f"{LI_sens:.3f}–{LS_sens:.3f}"
)

print(
    f"p = {p_sens:.4f}"
)


# ============================================================
# 17. RESÍDUOS E INFLUÊNCIA
#
# Pearson residual
# Deviance residual
# leverage
# Cook's distance
# ============================================================

influence = (
    modelo_final
    .get_influence()
)


summary_frame = (
    influence
    .summary_frame()
)


diagnostico = base_pred.copy()


diagnostico[
    "resid_pearson"
] = (
    modelo_final
    .resid_pearson
)


diagnostico[
    "resid_deviance"
] = (
    modelo_final
    .resid_dev
)


diagnostico[
    "leverage"
] = (
    summary_frame[
        "hat_diag"
    ].values
)


diagnostico[
    "cooks_d"
] = (
    summary_frame[
        "cooks_d"
    ].values
)


# ============================================================
# 18. RESUMO DOS DIAGNÓSTICOS
# ============================================================

n_resid_pearson_2 = int(
    (
        np.abs(
            diagnostico[
                "resid_pearson"
            ]
        )
        > 2
    ).sum()
)


n_resid_pearson_3 = int(
    (
        np.abs(
            diagnostico[
                "resid_pearson"
            ]
        )
        > 3
    ).sum()
)


limite_cook = (
    4
    / len(diagnostico)
)


n_cook = int(
    (
        diagnostico[
            "cooks_d"
        ]
        > limite_cook
    ).sum()
)


print("\n" + "=" * 115)
print("DIAGNÓSTICO DO MODELO")
print("=" * 115)

print(
    f"|Resíduo de Pearson| > 2: "
    f"{n_resid_pearson_2}"
)

print(
    f"|Resíduo de Pearson| > 3: "
    f"{n_resid_pearson_3}"
)

print(
    f"Limite indicativo de Cook "
    f"(4/n): {limite_cook:.4f}"
)

print(
    f"Observações acima do limite de Cook: "
    f"{n_cook}"
)

print(
    f"Cook máximo: "
    f"{diagnostico['cooks_d'].max():.4f}"
)

print(
    f"Leverage máximo: "
    f"{diagnostico['leverage'].max():.4f}"
)


# ============================================================
# 19. CINCO OBSERVAÇÕES MAIS INFLUENTES
# ============================================================

mais_influentes = (
    diagnostico
    .sort_values(
        "cooks_d",
        ascending=False
    )
    .head(5)
)


print("\nCinco observações com maior Cook's distance:\n")

print(
    mais_influentes[
        [
            "uso_estimulante_medicamentoso",
            "estresse_ord",
            "pressao_ord",
            "sono_menos_4h",
            "resid_pearson",
            "leverage",
            "cooks_d"
        ]
    ].to_string(
        index=True,
        formatters={
            "resid_pearson":
                "{:.3f}".format,

            "leverage":
                "{:.3f}".format,

            "cooks_d":
                "{:.4f}".format
        }
    )
)


# ============================================================
# 20. COMPLEXIDADE DOS MODELOS
# ============================================================

complexidade = []


for nome, modelo in modelos:

    eventos_modelo = int(
        modelo.model.endog.sum()
    )

    n_pred = (
        len(modelo.params)
        - 1
    )

    epp = (
        eventos_modelo
        / n_pred
        if n_pred > 0
        else np.nan
    )

    complexidade.append({
        "Modelo": nome,
        "Eventos": eventos_modelo,
        "Preditores": n_pred,
        "Eventos_por_preditor": epp
    })


complexidade = pd.DataFrame(
    complexidade
)


print("\n" + "=" * 115)
print("COMPLEXIDADE DOS MODELOS")
print("=" * 115)

print(
    complexidade.to_string(
        index=False,
        formatters={
            "Eventos_por_preditor":
                "{:.1f}".format
        }
    )
)


# ============================================================
# 21. SALVAR RESULTADOS
# ============================================================

with pd.ExcelWriter(
    SAIDA,
    engine="openpyxl"
) as writer:

    vif_df.to_excel(
        writer,
        sheet_name="VIF",
        index=False
    )

    resultado_modelos.to_excel(
        writer,
        sheet_name="Modelos",
        index=False
    )

    comparacao.to_excel(
        writer,
        sheet_name="Comparacao_modelos",
        index=False
    )

    mudanca_or.to_excel(
        writer,
        sheet_name="Estabilidade_OR",
        index=False
    )

    probabilidades.to_excel(
        writer,
        sheet_name="Probabilidades_IC95",
        index=False
    )

    diagnostico.to_excel(
        writer,
        sheet_name="Diagnostico",
        index=True
    )

    mais_influentes.to_excel(
        writer,
        sheet_name="Mais_influentes",
        index=True
    )

    complexidade.to_excel(
        writer,
        sheet_name="Complexidade",
        index=False
    )

    pd.DataFrame([
        {
            "N_correlacao": len(dados_corr),
            "Spearman_rho": rho,
            "p": p_corr
        }
    ]).to_excel(
        writer,
        sheet_name="Correlacao",
        index=False
    )

    pd.DataFrame([
        {
            "N": int(modelo_sens.nobs),
            "OR_estresse": OR_sens,
            "IC95_inf": LI_sens,
            "IC95_sup": LS_sens,
            "p": p_sens
        }
    ]).to_excel(
        writer,
        sheet_name="Sensibilidade",
        index=False
    )

    pd.DataFrame([
        {
            "Contraste":
                "Estresse muito alto - baixo",

            "Diferenca_pp":
                dif_pontual * 100,

            "IC95_inf_pp":
                dif_li * 100,

            "IC95_sup_pp":
                dif_ls * 100
        }
    ]).to_excel(
        writer,
        sheet_name="Contraste",
        index=False
    )


# ============================================================
# 22. FINAL
# ============================================================

print("\n" + "=" * 115)
print("ARQUIVO SALVO")
print("=" * 115)

print(SAIDA)

print("\nValidação concluída.")