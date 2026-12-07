import pandas as pd
import numpy as np
from pathlib import Path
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
    / "fatores_associados_uso_estimulantes.xlsx"
)


# ============================================================
# 2. LEITURA
# ============================================================

df = pd.read_excel(
    ARQUIVO,
    sheet_name="Banco_analitico"
)


# ============================================================
# 3. CONSTRUIR DESFECHO CORRIGIDO
#
# REGRA PRINCIPAL:
#
# Q10 (uso_medicamento) define elegibilidade.
#
# Q10 = Não
#     -> uso de estimulante = 0
#
# Q10 = Sim + estimulante identificado em Q11
#     -> uso de estimulante = 1
#
# Q10 = Sim + nenhum estimulante identificado
#     -> uso de estimulante = 0
#
# Q10 ausente
#     -> NaN
#
# Portanto, respostas inconsistentes em Q11 NÃO transformam
# um participante que respondeu "Não" em usuário.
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
# 4. BANCO ANALÍTICO
# ============================================================

analise = df[
    df["uso_estimulante_medicamentoso"].notna()
].copy()


# ============================================================
# 5. RESUMO DA AMOSTRA
# ============================================================

print("\n" + "=" * 115)
print("FATORES ASSOCIADOS AO USO DE ESTIMULANTES MEDICAMENTOSOS")
print("=" * 115)

print(f"\nN total do banco: {len(df)}")
print(f"N analítico: {len(analise)}")

n_est = int(
    analise[
        "uso_estimulante_medicamentoso"
    ].sum()
)

pct_est = (
    n_est
    / len(analise)
    * 100
)

print(
    f"Usuários de estimulantes: "
    f"{n_est}/{len(analise)} "
    f"({pct_est:.1f}%)"
)


# ============================================================
# 6. AUDITORIA DO DESFECHO
# ============================================================

print("\n" + "=" * 115)
print("AUDITORIA DO DESFECHO")
print("=" * 115)

auditoria = pd.crosstab(
    df["uso_medicamento"],
    df["uso_estimulante_medicamentoso"],
    margins=True,
    dropna=False
)

print(auditoria)


# ============================================================
# 7. IDENTIFICAR INCONSISTÊNCIAS Q10 × Q11
#
# Apenas auditoria.
# Esses registros NÃO alteram o desfecho principal.
# ============================================================

inconsistente_q10_q11 = (
    (df["uso_medicamento"] == 0)
    &
    (df["classe_estimulante"] == 1)
)

n_inconsistente = int(
    inconsistente_q10_q11.sum()
)

print(
    "\nParticipantes que responderam NÃO na Q10, "
    "mas apresentaram estimulante na Q11:"
)

print(f"N = {n_inconsistente}")


# ============================================================
# 8. PREVALÊNCIA DE ESTIMULANTE
# ============================================================

print("\n" + "=" * 115)
print("PREVALÊNCIA DE USO DE ESTIMULANTE MEDICAMENTOSO")
print("=" * 115)

print(
    f"{n_est}/{len(analise)} "
    f"({pct_est:.1f}%)"
)


# ============================================================
# 9. VARIÁVEIS ORDINAIS
# ============================================================

ordinais = [
    "estresse_ord",
    "pressao_ord",
    "horas_estudo_ord",
    "impacto_saude_mental_ord"
]


resumo_ordinais = []


for var in ordinais:

    for grupo in [0, 1]:

        sub = analise.loc[
            analise[
                "uso_estimulante_medicamentoso"
            ] == grupo,
            var
        ].dropna()

        resumo_ordinais.append({
            "Variavel": var,
            "Uso_estimulante": grupo,
            "N": len(sub),
            "Media": sub.mean(),
            "DP": sub.std(),
            "Mediana": sub.median(),
            "Q1": sub.quantile(0.25),
            "Q3": sub.quantile(0.75)
        })


resumo_ordinais = pd.DataFrame(
    resumo_ordinais
)


print("\n" + "=" * 115)
print("DESCRIÇÃO DAS VARIÁVEIS ORDINAIS")
print("=" * 115)

print(
    resumo_ordinais.to_string(
        index=False,
        formatters={
            "Media": "{:.2f}".format,
            "DP": "{:.2f}".format,
            "Mediana": "{:.2f}".format,
            "Q1": "{:.2f}".format,
            "Q3": "{:.2f}".format
        }
    )
)


# ============================================================
# 10. VARIÁVEIS BINÁRIAS
# ============================================================

binarias = [
    "sono_alterado",
    "sono_menos_4h",
    "dificuldade_dormir",
    "sono_menos_horas",
    "necessidade_apoio",
    "qualquer_estimulante_cotidiano"
]


resumo_binarias = []


print("\n" + "=" * 115)
print("VARIÁVEIS BINÁRIAS")
print("=" * 115)


for var in binarias:

    dados = analise[
        [
            "uso_estimulante_medicamentoso",
            var
        ]
    ].dropna()

    print(f"\n{var}")

    for grupo in [0, 1]:

        sub = dados[
            dados[
                "uso_estimulante_medicamentoso"
            ] == grupo
        ]

        n = len(sub)

        positivos = int(
            (sub[var] == 1).sum()
        )

        pct = (
            positivos / n * 100
            if n > 0
            else np.nan
        )

        resumo_binarias.append({
            "Variavel": var,
            "Uso_estimulante": grupo,
            "N": n,
            "N_positivo": positivos,
            "Percentual": pct
        })

        nome = (
            "Com estimulante"
            if grupo == 1
            else "Sem estimulante"
        )

        print(
            f"  {nome:20s}: "
            f"{positivos}/{n} "
            f"({pct:.1f}%)"
        )


resumo_binarias = pd.DataFrame(
    resumo_binarias
)


# ============================================================
# 11. VARIÁVEIS PARA ANÁLISE UNIVARIADA
# ============================================================

variaveis_univariadas = [
    "estresse_ord",
    "pressao_ord",
    "sono_alterado",
    "sono_menos_4h",
    "dificuldade_dormir",
    "sono_menos_horas",
    "horas_estudo_ord",
    "necessidade_apoio",
    "impacto_saude_mental_ord",
    "qualquer_estimulante_cotidiano"
]


# ============================================================
# 12. FUNÇÃO DE REGRESSÃO UNIVARIADA
# ============================================================

def regressao_univariada(var):

    dados = analise[
        [
            "uso_estimulante_medicamentoso",
            var
        ]
    ].dropna()

    try:

        modelo = smf.logit(
            f"""
            uso_estimulante_medicamentoso
            ~ {var}
            """,
            data=dados
        ).fit(disp=False)

        beta = modelo.params[var]

        ci = modelo.conf_int().loc[var]

        return {
            "Variavel": var,
            "N": int(modelo.nobs),
            "Beta": beta,
            "SE": modelo.bse[var],
            "OR": np.exp(beta),
            "IC95_inf": np.exp(ci.iloc[0]),
            "IC95_sup": np.exp(ci.iloc[1]),
            "p": modelo.pvalues[var]
        }

    except Exception as e:

        print(
            f"\nERRO na regressão univariada "
            f"de {var}: {e}"
        )

        return {
            "Variavel": var,
            "N": len(dados),
            "Beta": np.nan,
            "SE": np.nan,
            "OR": np.nan,
            "IC95_inf": np.nan,
            "IC95_sup": np.nan,
            "p": np.nan
        }


resultados_uni = pd.DataFrame([
    regressao_univariada(var)
    for var in variaveis_univariadas
])


# ============================================================
# 13. RESULTADOS UNIVARIADOS
# ============================================================

print("\n" + "=" * 115)
print("REGRESSÕES LOGÍSTICAS UNIVARIADAS")
print("=" * 115)

print(
    resultados_uni.to_string(
        index=False,
        formatters={
            "OR": "{:.3f}".format,
            "IC95_inf": "{:.3f}".format,
            "IC95_sup": "{:.3f}".format,
            "p": "{:.4f}".format
        }
    )
)


# ============================================================
# 14. MODELO 1
#
# Somente estresse.
# ============================================================

m1 = smf.logit(
    """
    uso_estimulante_medicamentoso
    ~ estresse_ord
    """,
    data=analise
).fit(disp=False)


# ============================================================
# 15. MODELO 2
#
# Estresse + pressão acadêmica.
# ============================================================

m2 = smf.logit(
    """
    uso_estimulante_medicamentoso
    ~ estresse_ord
    + pressao_ord
    """,
    data=analise
).fit(disp=False)


# ============================================================
# 16. MODELO 3A
#
# MODELO PRINCIPAL CANDIDATO:
# Estresse + pressão + alteração geral do sono.
# ============================================================

m3a = smf.logit(
    """
    uso_estimulante_medicamentoso
    ~ estresse_ord
    + pressao_ord
    + sono_alterado
    """,
    data=analise
).fit(disp=False)


# ============================================================
# 17. MODELO 3B
#
# MODELO ALTERNATIVO:
# Substitui alteração geral do sono por privação grave:
# dormir menos de 4 horas.
# ============================================================

m3b = smf.logit(
    """
    uso_estimulante_medicamentoso
    ~ estresse_ord
    + pressao_ord
    + sono_menos_4h
    """,
    data=analise
).fit(disp=False)


# ============================================================
# 18. MODELO 4
#
# Acrescenta horas de estudo ao modelo 3B.
# Exploratório.
# ============================================================

m4 = smf.logit(
    """
    uso_estimulante_medicamentoso
    ~ estresse_ord
    + pressao_ord
    + sono_menos_4h
    + horas_estudo_ord
    """,
    data=analise
).fit(disp=False)


# ============================================================
# 19. MODELO 5
#
# Acrescenta necessidade de apoio psicológico.
# Exploratório.
# ============================================================

m5 = smf.logit(
    """
    uso_estimulante_medicamentoso
    ~ estresse_ord
    + pressao_ord
    + sono_menos_4h
    + horas_estudo_ord
    + necessidade_apoio
    """,
    data=analise
).fit(disp=False)


# ============================================================
# 20. MODELO 6
#
# Acrescenta estimulantes cotidianos.
#
# Mantido como exploratório.
# Café/energéticos podem representar padrão comportamental
# correlacionado, não necessariamente confundimento.
# ============================================================

m6 = smf.logit(
    """
    uso_estimulante_medicamentoso
    ~ estresse_ord
    + pressao_ord
    + sono_menos_4h
    + horas_estudo_ord
    + necessidade_apoio
    + qualquer_estimulante_cotidiano
    """,
    data=analise
).fit(disp=False)


# ============================================================
# 21. FUNÇÃO PARA EXTRAIR MODELOS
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


# ============================================================
# 22. LISTA DE MODELOS
# ============================================================

modelos = [
    (
        "M1 - estresse",
        m1
    ),

    (
        "M2 - estresse + pressão",
        m2
    ),

    (
        "M3A - + sono alterado",
        m3a
    ),

    (
        "M3B - + menos de 4h",
        m3b
    ),

    (
        "M4 - + horas estudo",
        m4
    ),

    (
        "M5 - + apoio psicológico",
        m5
    ),

    (
        "M6 - + estimulantes cotidianos",
        m6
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
# 23. IMPRIMIR MODELOS
# ============================================================

print("\n" + "=" * 115)
print("MODELOS LOGÍSTICOS")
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
        f"Pseudo-R² McFadden = "
        f"{modelo.prsquared:.4f}"
    )

    print(
        f"p global = "
        f"{modelo.llr_pvalue:.4f}"
    )


# ============================================================
# 24. COMPARAÇÃO DIRETA M3A × M3B
# ============================================================

print("\n" + "=" * 115)
print("COMPARAÇÃO DOS MODELOS DE SONO")
print("=" * 115)

comparacao_sono = pd.DataFrame([
    {
        "Modelo":
            "M3A - sono alterado",

        "N":
            int(m3a.nobs),

        "AIC":
            m3a.aic,

        "BIC":
            m3a.bic,

        "Pseudo_R2":
            m3a.prsquared,

        "p_global":
            m3a.llr_pvalue,

        "OR_estresse":
            np.exp(
                m3a.params[
                    "estresse_ord"
                ]
            ),

        "p_estresse":
            m3a.pvalues[
                "estresse_ord"
            ],

        "OR_sono":
            np.exp(
                m3a.params[
                    "sono_alterado"
                ]
            ),

        "p_sono":
            m3a.pvalues[
                "sono_alterado"
            ]
    },

    {
        "Modelo":
            "M3B - menos de 4h",

        "N":
            int(m3b.nobs),

        "AIC":
            m3b.aic,

        "BIC":
            m3b.bic,

        "Pseudo_R2":
            m3b.prsquared,

        "p_global":
            m3b.llr_pvalue,

        "OR_estresse":
            np.exp(
                m3b.params[
                    "estresse_ord"
                ]
            ),

        "p_estresse":
            m3b.pvalues[
                "estresse_ord"
            ],

        "OR_sono":
            np.exp(
                m3b.params[
                    "sono_menos_4h"
                ]
            ),

        "p_sono":
            m3b.pvalues[
                "sono_menos_4h"
            ]
    }
])


print(
    comparacao_sono.to_string(
        index=False,
        formatters={
            "AIC": "{:.2f}".format,
            "BIC": "{:.2f}".format,
            "Pseudo_R2": "{:.4f}".format,
            "p_global": "{:.4f}".format,
            "OR_estresse": "{:.3f}".format,
            "p_estresse": "{:.4f}".format,
            "OR_sono": "{:.3f}".format,
            "p_sono": "{:.4f}".format
        }
    )
)


# ============================================================
# 25. ESTABILIDADE DO ESTRESSE
# ============================================================

estabilidade = []


for nome, modelo in modelos:

    if "estresse_ord" in modelo.params:

        ci = modelo.conf_int().loc[
            "estresse_ord"
        ]

        estabilidade.append({
            "Modelo": nome,

            "OR_estresse":
                np.exp(
                    modelo.params[
                        "estresse_ord"
                    ]
                ),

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
                    "estresse_ord"
                ]
        })


estabilidade = pd.DataFrame(
    estabilidade
)


print("\n" + "=" * 115)
print("ESTABILIDADE DA ASSOCIAÇÃO ENTRE ESTRESSE E ESTIMULANTES")
print("=" * 115)

print(
    estabilidade.to_string(
        index=False,
        formatters={
            "OR_estresse":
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
# 26. ESCOLHA PROVISÓRIA DO MODELO PRINCIPAL
#
# Usamos M3B provisoriamente porque:
#
# - mantém poucos preditores;
# - sono <4h é uma exposição mais específica;
# - apresentou associação bruta no script anterior.
#
# A escolha definitiva será feita APÓS comparar M3A × M3B.
# ============================================================

modelo_final = m3b


# ============================================================
# 27. BASE PARA PREDIÇÕES
# ============================================================

vars_final = [
    "uso_estimulante_medicamentoso",
    "estresse_ord",
    "pressao_ord",
    "sono_menos_4h"
]


base_pred = analise[
    vars_final
].dropna().copy()


# ============================================================
# 28. PROBABILIDADES MARGINAIS AJUSTADAS POR ESTRESSE
#
# Padronização marginal:
#
# Mantemos pressão e sono observados e atribuímos
# cada nível de estresse a todos os participantes.
# ============================================================

probabilidades = []


for nivel in [1, 2, 3, 4]:

    temp = base_pred.copy()

    temp["estresse_ord"] = nivel

    pred = modelo_final.predict(
        temp
    )

    probabilidades.append({
        "Estresse_ord":
            nivel,

        "Probabilidade_ajustada":
            pred.mean()
    })


probabilidades = pd.DataFrame(
    probabilidades
)


rotulos_estresse = {
    1: "Baixo",
    2: "Moderado",
    3: "Alto",
    4: "Muito alto"
}


probabilidades["Estresse"] = (
    probabilidades[
        "Estresse_ord"
    ].map(
        rotulos_estresse
    )
)


print("\n" + "=" * 115)
print("PROBABILIDADE AJUSTADA DE USO DE ESTIMULANTE POR ESTRESSE")
print("=" * 115)


for _, row in probabilidades.iterrows():

    print(
        f"{row['Estresse']:12s}: "
        f"{row['Probabilidade_ajustada'] * 100:.1f}%"
    )


# ============================================================
# 29. PREVALÊNCIA OBSERVADA POR ESTRESSE
# ============================================================

observado_estresse = (
    analise
    .groupby(
        "estresse_ord"
    )[
        "uso_estimulante_medicamentoso"
    ]
    .agg([
        "count",
        "sum",
        "mean"
    ])
    .reset_index()
)


observado_estresse[
    "Estresse"
] = (
    observado_estresse[
        "estresse_ord"
    ].map(
        rotulos_estresse
    )
)


observado_estresse[
    "Percentual"
] = (
    observado_estresse[
        "mean"
    ]
    * 100
)


print("\n" + "=" * 115)
print("PREVALÊNCIA OBSERVADA DE ESTIMULANTE POR ESTRESSE")
print("=" * 115)


for _, row in observado_estresse.iterrows():

    print(
        f"{row['Estresse']:12s}: "
        f"{int(row['sum'])}/"
        f"{int(row['count'])} "
        f"({row['Percentual']:.1f}%)"
    )


# ============================================================
# 30. PREVALÊNCIA POR PRIVAÇÃO GRAVE DE SONO
# ============================================================

print("\n" + "=" * 115)
print("USO DE ESTIMULANTE × SONO <4 HORAS")
print("=" * 115)


sono4 = (
    analise
    .groupby(
        "sono_menos_4h"
    )[
        "uso_estimulante_medicamentoso"
    ]
    .agg([
        "count",
        "sum",
        "mean"
    ])
    .reset_index()
)


for _, row in sono4.iterrows():

    grupo = (
        "Sono <4h"
        if row["sono_menos_4h"] == 1
        else "Não <4h"
    )

    print(
        f"{grupo:15s}: "
        f"{int(row['sum'])}/"
        f"{int(row['count'])} "
        f"({row['mean'] * 100:.1f}%)"
    )


# ============================================================
# 31. EVENTOS POR PREDITOR
# ============================================================

eventos = int(
    base_pred[
        "uso_estimulante_medicamentoso"
    ].sum()
)

n_preditores = (
    len(modelo_final.params)
    - 1
)

eventos_por_preditor = (
    eventos
    / n_preditores
)


print("\n" + "=" * 115)
print("COMPLEXIDADE DO MODELO PRINCIPAL PROVISÓRIO")
print("=" * 115)

print(
    f"Eventos: {eventos}"
)

print(
    f"Preditores: {n_preditores}"
)

print(
    f"Eventos por preditor: "
    f"{eventos_por_preditor:.1f}"
)


# ============================================================
# 32. TABELA-RESUMO DO MODELO PRINCIPAL
# ============================================================

modelo_principal_tabela = extrair_modelo(
    modelo_final,
    "Modelo principal provisório - M3B"
)


# ============================================================
# 33. SALVAR RESULTADOS
# ============================================================

with pd.ExcelWriter(
    SAIDA,
    engine="openpyxl"
) as writer:

    auditoria.to_excel(
        writer,
        sheet_name="Auditoria"
    )

    resumo_ordinais.to_excel(
        writer,
        sheet_name="Descritivo_ordinais",
        index=False
    )

    resumo_binarias.to_excel(
        writer,
        sheet_name="Descritivo_binarias",
        index=False
    )

    resultados_uni.to_excel(
        writer,
        sheet_name="Univariadas",
        index=False
    )

    resultado_modelos.to_excel(
        writer,
        sheet_name="Modelos",
        index=False
    )

    comparacao_sono.to_excel(
        writer,
        sheet_name="Comparacao_sono",
        index=False
    )

    estabilidade.to_excel(
        writer,
        sheet_name="Estabilidade_estresse",
        index=False
    )

    probabilidades.to_excel(
        writer,
        sheet_name="Prob_ajustadas",
        index=False
    )

    observado_estresse.to_excel(
        writer,
        sheet_name="Estresse_observado",
        index=False
    )

    sono4.to_excel(
        writer,
        sheet_name="Sono_menos_4h",
        index=False
    )

    modelo_principal_tabela.to_excel(
        writer,
        sheet_name="Modelo_principal",
        index=False
    )


# ============================================================
# 34. FINAL
# ============================================================

print("\n" + "=" * 115)
print("ARQUIVO SALVO")
print("=" * 115)

print(SAIDA)

print("\nAnálise concluída.")