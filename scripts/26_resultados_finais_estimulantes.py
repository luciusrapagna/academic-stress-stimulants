# ============================================================
# SCRIPT 26
# RESULTADOS FINAIS — USO DE ESTIMULANTES MEDICAMENTOSOS
#
# Projeto:
# Estresse acadêmico e uso de medicamentos entre estudantes
# da área da saúde
#
# Desfecho:
# Uso de estimulante medicamentoso
#
# Exposição principal:
# Estresse acadêmico ordinal
#
# Modelo principal definitivo:
# uso_estimulante ~ estresse_ord + sono_menos_4h
#
# Saídas:
# 1. Regressão logística bruta e ajustada
# 2. Prevalências observadas por nível de estresse
# 3. IC95% de Wilson
# 4. Probabilidades marginais ajustadas + IC95%
# 5. Contraste muito alto vs baixo
# 6. Resultados sobre sono <4 horas
# 7. Figura ajustada
# 8. Figura observada
# 9. Arquivo Excel final
# ============================================================


import pandas as pd
import numpy as np
from pathlib import Path

import statsmodels.formula.api as smf
import matplotlib.pyplot as plt


# ============================================================
# 1. CAMINHOS
# ============================================================

BASE = Path(__file__).resolve().parent.parent

ARQUIVO = (
    BASE
    / "dados"
    / "banco_analitico_expandido.xlsx"
)

SAIDA_XLSX = (
    BASE
    / "tabelas"
    / "resultados_finais_estimulantes.xlsx"
)

FIGURA_GRADIENTE_PNG = (
    BASE
    / "figuras"
    / "figura_gradiente_estresse_estimulantes.png"
)

FIGURA_GRADIENTE_PDF = (
    BASE
    / "figuras"
    / "figura_gradiente_estresse_estimulantes.pdf"
)

FIGURA_OBSERVADO_PNG = (
    BASE
    / "figuras"
    / "figura_prevalencia_observada_estimulantes.png"
)

FIGURA_OBSERVADO_PDF = (
    BASE
    / "figuras"
    / "figura_prevalencia_observada_estimulantes.pdf"
)


# ============================================================
# 2. CRIAR DIRETÓRIOS
# ============================================================

SAIDA_XLSX.parent.mkdir(
    parents=True,
    exist_ok=True
)

FIGURA_GRADIENTE_PNG.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 3. LEITURA DO BANCO
# ============================================================

df = pd.read_excel(
    ARQUIVO,
    sheet_name="Banco_analitico"
)


# ============================================================
# 4. CONSTRUÇÃO DEFINITIVA DO DESFECHO
#
# Q10 é soberana para elegibilidade.
#
# Q10 = Não
#     -> estimulante = 0
#
# Q10 = Sim + estimulante identificado
#     -> estimulante = 1
#
# Q10 = Sim + sem estimulante identificado
#     -> estimulante = 0
#
# Q10 ausente
#     -> NaN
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


# ============================================================
# 5. BANCO ANALÍTICO
# ============================================================

analise = df[
    df[
        "uso_estimulante_medicamentoso"
    ].notna()
].copy()


# ============================================================
# 6. AUDITORIA INICIAL
# ============================================================

print("\n" + "=" * 110)
print("RESULTADOS FINAIS — USO DE ESTIMULANTES MEDICAMENTOSOS")
print("=" * 110)

print(
    f"\nN total = {len(df)}"
)

print(
    f"N analítico = {len(analise)}"
)


n_eventos = int(
    analise[
        "uso_estimulante_medicamentoso"
    ].sum()
)


prevalencia_total = (
    n_eventos
    /
    len(analise)
    *
    100
)


print(
    f"Usuários de estimulantes = "
    f"{n_eventos}/{len(analise)} "
    f"({prevalencia_total:.1f}%)"
)


# ============================================================
# 7. AUDITORIA Q10 × DESFECHO
# ============================================================

auditoria = pd.crosstab(
    df["uso_medicamento"],
    df["uso_estimulante_medicamentoso"],
    margins=True,
    dropna=False
)


print("\n" + "=" * 110)
print("AUDITORIA DO DESFECHO")
print("=" * 110)

print(auditoria)


# ============================================================
# 8. MODELO BRUTO
#
# Uso de estimulante ~ estresse
# ============================================================

modelo_bruto = smf.logit(
    """
    uso_estimulante_medicamentoso
    ~ estresse_ord
    """,
    data=analise
).fit(
    disp=False
)


# ============================================================
# 9. MODELO FINAL DEFINITIVO
#
# Uso de estimulante
# ~ estresse acadêmico
# + privação grave de sono (<4 horas)
# ============================================================

modelo_final = smf.logit(
    """
    uso_estimulante_medicamentoso
    ~ estresse_ord
    + sono_menos_4h
    """,
    data=analise
).fit(
    disp=False
)


# ============================================================
# 10. FUNÇÃO PARA EXTRAIR RESULTADOS
# ============================================================

def resultado_variavel(
    modelo,
    variavel,
    nome_modelo,
    nome_variavel
):

    beta = modelo.params[
        variavel
    ]

    se = modelo.bse[
        variavel
    ]

    ci = modelo.conf_int().loc[
        variavel
    ]

    return {

        "Modelo":
            nome_modelo,

        "Variavel":
            nome_variavel,

        "Beta":
            beta,

        "SE":
            se,

        "OR":
            np.exp(beta),

        "IC95_inf":
            np.exp(
                ci.iloc[0]
            ),

        "IC95_sup":
            np.exp(
                ci.iloc[1]
            ),

        "p":
            modelo.pvalues[
                variavel
            ],

        "N":
            int(
                modelo.nobs
            ),

        "AIC":
            modelo.aic,

        "BIC":
            modelo.bic,

        "Pseudo_R2":
            modelo.prsquared,

        "p_global":
            modelo.llr_pvalue
    }


# ============================================================
# 11. TABELA FINAL DE REGRESSÃO
# ============================================================

tabela_modelos = pd.DataFrame([
    resultado_variavel(
        modelo_bruto,
        "estresse_ord",
        "Bruto",
        "Estresse acadêmico"
    ),

    resultado_variavel(
        modelo_final,
        "estresse_ord",
        "Ajustado",
        "Estresse acadêmico"
    ),

    resultado_variavel(
        modelo_final,
        "sono_menos_4h",
        "Ajustado",
        "Sono <4 horas"
    )
])


print("\n" + "=" * 110)
print("TABELA FINAL DE REGRESSÃO")
print("=" * 110)


print(
    tabela_modelos[
        [
            "Modelo",
            "Variavel",
            "OR",
            "IC95_inf",
            "IC95_sup",
            "p"
        ]
    ].to_string(
        index=False,
        formatters={

            "OR":
                "{:.3f}".format,

            "IC95_inf":
                "{:.3f}".format,

            "IC95_sup":
                "{:.3f}".format,

            "p":
                "{:.4f}".format
        }
    )
)


# ============================================================
# 12. PREVALÊNCIA OBSERVADA POR ESTRESSE
# ============================================================

rotulos_estresse = {

    1: "Baixo",

    2: "Moderado",

    3: "Alto",

    4: "Muito alto"
}


observado = (
    analise
    .groupby(
        "estresse_ord"
    )[
        "uso_estimulante_medicamentoso"
    ]
    .agg(
        N="count",
        Usuarios="sum",
        Proporcao="mean"
    )
    .reset_index()
)


observado[
    "Estresse"
] = (
    observado[
        "estresse_ord"
    ].map(
        rotulos_estresse
    )
)


observado[
    "Percentual"
] = (
    observado[
        "Proporcao"
    ]
    *
    100
)


print("\n" + "=" * 110)
print("PREVALÊNCIA OBSERVADA")
print("=" * 110)


for _, row in observado.iterrows():

    print(
        f"{row['Estresse']:12s}: "
        f"{int(row['Usuarios'])}/"
        f"{int(row['N'])} "
        f"({row['Percentual']:.1f}%)"
    )


# ============================================================
# 13. IC95% DE WILSON
#
# Adequado inclusive quando:
#
# x = 0
# ou
# x = n
# ============================================================

def wilson_ci(
    sucessos,
    n,
    z=1.959963984540054
):

    if n <= 0:

        return (
            np.nan,
            np.nan
        )


    sucessos = float(
        sucessos
    )

    n = float(
        n
    )


    p = (
        sucessos
        /
        n
    )


    denominador = (
        1
        +
        (
            z ** 2
            /
            n
        )
    )


    centro = (
        p
        +
        (
            z ** 2
            /
            (
                2
                *
                n
            )
        )
    ) / denominador


    termo = (
        (
            p
            *
            (
                1
                -
                p
            )
            /
            n
        )
        +
        (
            z ** 2
            /
            (
                4
                *
                n ** 2
            )
        )
    )


    margem = (
        z
        *
        np.sqrt(
            termo
        )
        /
        denominador
    )


    limite_inferior = (
        centro
        -
        margem
    )


    limite_superior = (
        centro
        +
        margem
    )


    # Proteção numérica
    limite_inferior = max(
        0.0,
        limite_inferior
    )

    limite_superior = min(
        1.0,
        limite_superior
    )


    return (
        limite_inferior,
        limite_superior
    )


# ============================================================
# 14. APLICAR IC DE WILSON
# ============================================================

ic_observado = observado.apply(
    lambda row: wilson_ci(
        row["Usuarios"],
        row["N"]
    ),
    axis=1
)


observado[
    "IC95_inf"
] = [
    x[0]
    for x in ic_observado
]


observado[
    "IC95_sup"
] = [
    x[1]
    for x in ic_observado
]


observado[
    "IC95_inf_pct"
] = (
    observado[
        "IC95_inf"
    ]
    *
    100
)


observado[
    "IC95_sup_pct"
] = (
    observado[
        "IC95_sup"
    ]
    *
    100
)


# ============================================================
# 15. MOSTRAR IC OBSERVADO
# ============================================================

print("\n" + "=" * 110)
print("PREVALÊNCIA OBSERVADA + IC95% DE WILSON")
print("=" * 110)


for _, row in observado.iterrows():

    print(
        f"{row['Estresse']:12s}: "
        f"{row['Percentual']:.1f}% "
        f"(IC95% "
        f"{row['IC95_inf_pct']:.1f}–"
        f"{row['IC95_sup_pct']:.1f}%)"
    )


# ============================================================
# 16. BASE PARA PADRONIZAÇÃO MARGINAL
#
# MODELO:
# estresse + sono <4h
# ============================================================

base_pred = analise[
    [
        "uso_estimulante_medicamentoso",
        "estresse_ord",
        "sono_menos_4h"
    ]
].dropna().copy()


# ============================================================
# 17. SIMULAÇÃO PARAMÉTRICA
#
# 10.000 simulações
# seed fixa
# ============================================================

SEED = 20261005

N_SIM = 10000


rng = np.random.default_rng(
    SEED
)


beta_hat = (
    modelo_final
    .params
    .values
)


cov_beta = (
    modelo_final
    .cov_params()
    .values
)


beta_sim = rng.multivariate_normal(
    mean=beta_hat,
    cov=cov_beta,
    size=N_SIM
)


# ============================================================
# 18. FUNÇÃO LOGÍSTICA NUMERICAMENTE ESTÁVEL
# ============================================================

def logistic(x):

    x = np.clip(
        x,
        -700,
        700
    )

    return (
        1
        /
        (
            1
            +
            np.exp(
                -x
            )
        )
    )


# ============================================================
# 19. PROBABILIDADE MARGINAL POR NÍVEL DE ESTRESSE
#
# Padronização marginal:
#
# para cada nível de estresse:
#
# 1. todos recebem aquele nível;
# 2. sono permanece como observado;
# 3. calcula-se a probabilidade individual;
# 4. obtém-se a média da população;
# 5. IC95% obtido por simulação paramétrica.
# ============================================================

def probabilidade_nivel_estresse(
    nivel
):

    temp = base_pred.copy()


    temp[
        "estresse_ord"
    ] = nivel


    # Ordem das variáveis no modelo:
    #
    # Intercept
    # estresse_ord
    # sono_menos_4h

    X_pred = np.column_stack([
        np.ones(
            len(temp)
        ),

        temp[
            "estresse_ord"
        ].values,

        temp[
            "sono_menos_4h"
        ].values
    ])


    # ----------------------------------------
    # Estimativa pontual
    # ----------------------------------------

    eta = (
        X_pred
        @
        beta_hat
    )


    prob = logistic(
        eta
    )


    media = (
        prob.mean()
    )


    # ----------------------------------------
    # Simulações para IC95%
    # ----------------------------------------

    eta_sim = (
        X_pred
        @
        beta_sim.T
    )


    prob_sim = logistic(
        eta_sim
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


    return (
        media,
        li,
        ls,
        medias_sim
    )


# ============================================================
# 20. CALCULAR PROBABILIDADES AJUSTADAS
# ============================================================

probabilidades = []

simulacoes_por_nivel = {}


for nivel in [
    1,
    2,
    3,
    4
]:

    (
        media,
        li,
        ls,
        sim
    ) = probabilidade_nivel_estresse(
        nivel
    )


    simulacoes_por_nivel[
        nivel
    ] = sim


    probabilidades.append({

        "Estresse_ord":
            nivel,

        "Estresse":
            rotulos_estresse[
                nivel
            ],

        "Probabilidade":
            media,

        "IC95_inf":
            li,

        "IC95_sup":
            ls,

        "Percentual":
            media
            *
            100,

        "IC95_inf_pct":
            li
            *
            100,

        "IC95_sup_pct":
            ls
            *
            100
    })


probabilidades = pd.DataFrame(
    probabilidades
)


# ============================================================
# 21. IMPRIMIR PROBABILIDADES AJUSTADAS
# ============================================================

print("\n" + "=" * 110)
print("PROBABILIDADES AJUSTADAS — MODELO FINAL")
print("=" * 110)


for _, row in probabilidades.iterrows():

    print(
        f"{row['Estresse']:12s}: "
        f"{row['Percentual']:.1f}% "
        f"(IC95% "
        f"{row['IC95_inf_pct']:.1f}–"
        f"{row['IC95_sup_pct']:.1f}%)"
    )


# ============================================================
# 22. CONTRASTE
#
# MUITO ALTO × BAIXO
# ============================================================

dif_sim = (
    simulacoes_por_nivel[4]
    -
    simulacoes_por_nivel[1]
)


prob_baixo = (
    probabilidades.loc[
        probabilidades[
            "Estresse_ord"
        ] == 1,
        "Probabilidade"
    ].iloc[0]
)


prob_muito_alto = (
    probabilidades.loc[
        probabilidades[
            "Estresse_ord"
        ] == 4,
        "Probabilidade"
    ].iloc[0]
)


diferenca = (
    prob_muito_alto
    -
    prob_baixo
)


dif_li = np.quantile(
    dif_sim,
    0.025
)


dif_ls = np.quantile(
    dif_sim,
    0.975
)


contraste = pd.DataFrame([
    {

        "Contraste":
            "Muito alto - baixo",

        "Diferenca":
            diferenca,

        "Diferenca_pp":
            diferenca
            *
            100,

        "IC95_inf":
            dif_li,

        "IC95_sup":
            dif_ls,

        "IC95_inf_pp":
            dif_li
            *
            100,

        "IC95_sup_pp":
            dif_ls
            *
            100
    }
])


print("\n" + "=" * 110)
print("CONTRASTE AJUSTADO")
print("=" * 110)


print(
    f"Muito alto versus baixo: "
    f"{diferenca * 100:.1f} "
    f"pontos percentuais"
)


print(
    f"IC95%: "
    f"{dif_li * 100:.1f} a "
    f"{dif_ls * 100:.1f} "
    f"pontos percentuais"
)


# ============================================================
# 23. USO DE ESTIMULANTE × SONO <4H
# ============================================================

sono = (
    analise
    .groupby(
        "sono_menos_4h"
    )[
        "uso_estimulante_medicamentoso"
    ]
    .agg(
        N="count",
        Usuarios="sum",
        Proporcao="mean"
    )
    .reset_index()
)


sono[
    "Grupo"
] = np.where(
    sono[
        "sono_menos_4h"
    ] == 1,

    "<4 horas",

    "Demais estudantes"
)


sono[
    "Percentual"
] = (
    sono[
        "Proporcao"
    ]
    *
    100
)


print("\n" + "=" * 110)
print("USO DE ESTIMULANTE SEGUNDO SONO <4 HORAS")
print("=" * 110)


for _, row in sono.iterrows():

    print(
        f"{row['Grupo']:20s}: "
        f"{int(row['Usuarios'])}/"
        f"{int(row['N'])} "
        f"({row['Percentual']:.1f}%)"
    )


# ============================================================
# 24. RESUMO DO MODELO FINAL
# ============================================================

eventos_modelo = int(
    modelo_final
    .model
    .endog
    .sum()
)


n_preditores = (
    len(
        modelo_final.params
    )
    -
    1
)


eventos_por_preditor = (
    eventos_modelo
    /
    n_preditores
)


resumo_modelo = pd.DataFrame([
    {

        "N":
            int(
                modelo_final.nobs
            ),

        "Eventos":
            eventos_modelo,

        "Preditores":
            n_preditores,

        "Eventos_por_preditor":
            eventos_por_preditor,

        "AIC":
            modelo_final.aic,

        "BIC":
            modelo_final.bic,

        "Pseudo_R2":
            modelo_final.prsquared,

        "p_global":
            modelo_final.llr_pvalue
    }
])


print("\n" + "=" * 110)
print("RESUMO DO MODELO FINAL")
print("=" * 110)


print(
    f"N = {int(modelo_final.nobs)}"
)


print(
    f"Eventos = {eventos_modelo}"
)


print(
    f"Preditores = {n_preditores}"
)


print(
    f"Eventos por preditor = "
    f"{eventos_por_preditor:.1f}"
)


print(
    f"AIC = "
    f"{modelo_final.aic:.2f}"
)


print(
    f"BIC = "
    f"{modelo_final.bic:.2f}"
)


print(
    f"Pseudo-R² McFadden = "
    f"{modelo_final.prsquared:.4f}"
)


print(
    f"p global = "
    f"{modelo_final.llr_pvalue:.4f}"
)


# ============================================================
# 25. FIGURA 1
#
# PROBABILIDADE AJUSTADA
# ============================================================

x = np.arange(
    len(probabilidades)
)


y = (
    probabilidades[
        "Percentual"
    ].to_numpy(
        dtype=float
    )
)


li = (
    probabilidades[
        "IC95_inf_pct"
    ].to_numpy(
        dtype=float
    )
)


ls = (
    probabilidades[
        "IC95_sup_pct"
    ].to_numpy(
        dtype=float
    )
)


# ============================================================
# CORREÇÃO DEFINITIVA DO YERR
#
# matplotlib exige:
#
# yerr >= 0
#
# np.maximum impede qualquer valor negativo decorrente
# de arredondamento numérico.
# ============================================================

erro_inf = np.maximum(
    y - li,
    0.0
)


erro_sup = np.maximum(
    ls - y,
    0.0
)


fig, ax = plt.subplots(
    figsize=(
        7.2,
        5.4
    )
)


ax.errorbar(
    x,
    y,
    yerr=np.vstack([
        erro_inf,
        erro_sup
    ]),
    fmt="o-",
    linewidth=1.8,
    markersize=7,
    capsize=5
)


ax.set_xticks(
    x
)


ax.set_xticklabels(
    probabilidades[
        "Estresse"
    ]
)


ax.set_xlabel(
    "Nível de estresse acadêmico"
)


ax.set_ylabel(
    "Probabilidade ajustada de uso de estimulantes (%)"
)


limite_superior_fig1 = max(
    50,
    np.nanmax(
        ls
    )
    +
    8
)


ax.set_ylim(
    0,
    limite_superior_fig1
)


ax.spines[
    "top"
].set_visible(
    False
)


ax.spines[
    "right"
].set_visible(
    False
)


ax.grid(
    axis="y",
    alpha=0.20
)


for i, row in probabilidades.iterrows():

    ax.annotate(
        f"{row['Percentual']:.1f}%",
        (
            i,
            row[
                "Percentual"
            ]
        ),
        xytext=(
            0,
            10
        ),
        textcoords="offset points",
        ha="center",
        fontsize=9
    )


fig.tight_layout()


fig.savefig(
    FIGURA_GRADIENTE_PNG,
    dpi=600,
    bbox_inches="tight"
)


fig.savefig(
    FIGURA_GRADIENTE_PDF,
    bbox_inches="tight"
)


plt.close(
    fig
)


# ============================================================
# 26. FIGURA 2
#
# PREVALÊNCIA OBSERVADA + IC95% WILSON
# ============================================================

x2 = np.arange(
    len(observado)
)


y2 = (
    observado[
        "Percentual"
    ].to_numpy(
        dtype=float
    )
)


li2 = (
    observado[
        "IC95_inf_pct"
    ].to_numpy(
        dtype=float
    )
)


ls2 = (
    observado[
        "IC95_sup_pct"
    ].to_numpy(
        dtype=float
    )
)


# ============================================================
# CORREÇÃO DEFINITIVA DO ERRO
#
# Especialmente importante para:
#
# 0/7 = 0%
#
# O limite inferior de Wilson é 0.
# Por segurança numérica, nenhuma diferença pode
# permanecer negativa.
# ============================================================

erro_inf2 = np.maximum(
    y2 - li2,
    0.0
)


erro_sup2 = np.maximum(
    ls2 - y2,
    0.0
)


fig, ax = plt.subplots(
    figsize=(
        7.2,
        5.4
    )
)


ax.errorbar(
    x2,
    y2,
    yerr=np.vstack([
        erro_inf2,
        erro_sup2
    ]),
    fmt="o",
    markersize=7,
    capsize=5
)


ax.set_xticks(
    x2
)


ax.set_xticklabels(
    observado[
        "Estresse"
    ]
)


ax.set_xlabel(
    "Nível de estresse acadêmico"
)


ax.set_ylabel(
    "Prevalência observada de uso de estimulantes (%)"
)


limite_superior_fig2 = max(
    50,
    np.nanmax(
        ls2
    )
    +
    8
)


ax.set_ylim(
    0,
    limite_superior_fig2
)


ax.spines[
    "top"
].set_visible(
    False
)


ax.spines[
    "right"
].set_visible(
    False
)


ax.grid(
    axis="y",
    alpha=0.20
)


for i, row in observado.iterrows():

    ax.annotate(
        (
            f"{row['Percentual']:.1f}%\n"
            f"({int(row['Usuarios'])}/"
            f"{int(row['N'])})"
        ),
        (
            i,
            row[
                "Percentual"
            ]
        ),
        xytext=(
            0,
            10
        ),
        textcoords="offset points",
        ha="center",
        fontsize=8.5
    )


fig.tight_layout()


fig.savefig(
    FIGURA_OBSERVADO_PNG,
    dpi=600,
    bbox_inches="tight"
)


fig.savefig(
    FIGURA_OBSERVADO_PDF,
    bbox_inches="tight"
)


plt.close(
    fig
)


# ============================================================
# 27. SALVAR RESULTADOS EM EXCEL
# ============================================================

with pd.ExcelWriter(
    SAIDA_XLSX,
    engine="openpyxl"
) as writer:


    auditoria.to_excel(
        writer,
        sheet_name="Auditoria"
    )


    tabela_modelos.to_excel(
        writer,
        sheet_name="Regressao_final",
        index=False
    )


    observado.to_excel(
        writer,
        sheet_name="Prevalencia_observada",
        index=False
    )


    probabilidades.to_excel(
        writer,
        sheet_name="Probabilidades_ajustadas",
        index=False
    )


    contraste.to_excel(
        writer,
        sheet_name="Contraste",
        index=False
    )


    sono.to_excel(
        writer,
        sheet_name="Sono_4h",
        index=False
    )


    resumo_modelo.to_excel(
        writer,
        sheet_name="Resumo_modelo",
        index=False
    )


# ============================================================
# 28. EXTRAIR ESTIMATIVAS PARA RESUMO
# ============================================================

linha_bruta = tabela_modelos[
    (
        tabela_modelos[
            "Modelo"
        ] == "Bruto"
    )
    &
    (
        tabela_modelos[
            "Variavel"
        ] == "Estresse acadêmico"
    )
].iloc[0]


linha_estresse_aj = tabela_modelos[
    (
        tabela_modelos[
            "Modelo"
        ] == "Ajustado"
    )
    &
    (
        tabela_modelos[
            "Variavel"
        ] == "Estresse acadêmico"
    )
].iloc[0]


linha_sono_aj = tabela_modelos[
    (
        tabela_modelos[
            "Modelo"
        ] == "Ajustado"
    )
    &
    (
        tabela_modelos[
            "Variavel"
        ] == "Sono <4 horas"
    )
].iloc[0]


# ============================================================
# 29. RESUMO FINAL PARA CONFERÊNCIA
# ============================================================

print("\n" + "=" * 110)
print("RESUMO FINAL PARA O ARTIGO")
print("=" * 110)


print(
    f"""
Prevalência de uso de estimulantes medicamentosos:
{n_eventos}/{len(analise)} ({prevalencia_total:.1f}%).

ASSOCIAÇÃO BRUTA
Estresse acadêmico:
OR = {linha_bruta['OR']:.3f}
IC95% = {linha_bruta['IC95_inf']:.3f}–{linha_bruta['IC95_sup']:.3f}
p = {linha_bruta['p']:.4f}

MODELO AJUSTADO
Estresse acadêmico:
OR ajustada = {linha_estresse_aj['OR']:.3f}
IC95% = {linha_estresse_aj['IC95_inf']:.3f}–{linha_estresse_aj['IC95_sup']:.3f}
p = {linha_estresse_aj['p']:.4f}

Sono <4 horas:
OR ajustada = {linha_sono_aj['OR']:.3f}
IC95% = {linha_sono_aj['IC95_inf']:.3f}–{linha_sono_aj['IC95_sup']:.3f}
p = {linha_sono_aj['p']:.4f}

Probabilidade ajustada:
Baixo = {probabilidades.loc[probabilidades['Estresse_ord'] == 1, 'Percentual'].iloc[0]:.1f}%
Moderado = {probabilidades.loc[probabilidades['Estresse_ord'] == 2, 'Percentual'].iloc[0]:.1f}%
Alto = {probabilidades.loc[probabilidades['Estresse_ord'] == 3, 'Percentual'].iloc[0]:.1f}%
Muito alto = {probabilidades.loc[probabilidades['Estresse_ord'] == 4, 'Percentual'].iloc[0]:.1f}%

Diferença ajustada muito alto versus baixo:
{diferenca * 100:.1f} pontos percentuais
IC95% = {dif_li * 100:.1f} a {dif_ls * 100:.1f} pontos percentuais.
"""
)


# ============================================================
# 30. ARQUIVOS GERADOS
# ============================================================

print("\n" + "=" * 110)
print("ARQUIVOS GERADOS")
print("=" * 110)


print(
    SAIDA_XLSX
)


print(
    FIGURA_GRADIENTE_PNG
)


print(
    FIGURA_GRADIENTE_PDF
)


print(
    FIGURA_OBSERVADO_PNG
)


print(
    FIGURA_OBSERVADO_PDF
)


print("\n" + "=" * 110)
print("ANÁLISE FINAL CONCLUÍDA COM SUCESSO")
print("=" * 110)