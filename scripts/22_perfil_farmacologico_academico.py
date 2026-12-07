import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import chi2_contingency, fisher_exact
import statsmodels.api as sm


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
    / "perfil_farmacologico_academico.xlsx"
)


# ============================================================
# 2. LEITURA
# ============================================================

df = pd.read_excel(
    ARQUIVO,
    sheet_name="Banco_analitico"
)

usuarios = df[
    df["uso_medicamento"] == 1
].copy()


print("\n" + "=" * 110)
print("ANÁLISE DO PERFIL FARMACOLÓGICO E CONTEXTO ACADÊMICO")
print("=" * 110)

print(f"\nUsuários de medicamentos: {len(usuarios)}")


# ============================================================
# 3. CRIAR GRUPOS MUTUAMENTE EXCLUSIVOS
# ============================================================

def grupo_farmaco(row):

    est = row["classe_estimulante"] == 1

    outro = any([
        row["classe_benzodiazepinico"] == 1,
        row["classe_antidepressivo"] == 1,
        row["classe_ansiolitico_nao_benzo"] == 1,
        row["classe_hipnotico"] == 1,
        row["classe_antipsicotico"] == 1,
        row["classe_estabilizador_humor"] == 1,
        row["classe_canabinoide"] == 1
    ])

    if est and outro:
        return "Uso combinado"

    if est:
        return "Somente estimulante"

    if outro:
        return "Psicofármaco não estimulante"

    return "Outro/não classificado"


usuarios["grupo_farmacologico"] = usuarios.apply(
    grupo_farmaco,
    axis=1
)


ordem_grupos = [
    "Somente estimulante",
    "Psicofármaco não estimulante",
    "Uso combinado",
    "Outro/não classificado"
]


# ============================================================
# 4. DISTRIBUIÇÃO DOS GRUPOS
# ============================================================

print("\n" + "=" * 110)
print("DISTRIBUIÇÃO DOS GRUPOS")
print("=" * 110)

freq = (
    usuarios["grupo_farmacologico"]
    .value_counts()
    .reindex(ordem_grupos)
    .dropna()
)

for grupo, n in freq.items():

    pct = n / len(usuarios) * 100

    print(
        f"{grupo:40s} "
        f"n={n:3d} "
        f"({pct:.1f}%)"
    )


# ============================================================
# 5. FUNÇÃO PARA DESCREVER VARIÁVEL BINÁRIA POR GRUPO
# ============================================================

def tabela_binaria(var):

    linhas = []

    for grupo in ordem_grupos:

        sub = usuarios[
            usuarios["grupo_farmacologico"] == grupo
        ]

        validos = sub[var].notna().sum()

        positivos = (
            sub[var] == 1
        ).sum()

        pct = (
            positivos / validos * 100
            if validos > 0
            else np.nan
        )

        linhas.append({
            "Grupo": grupo,
            "Variavel": var,
            "N_valido": validos,
            "N_positivo": positivos,
            "Percentual": pct
        })

    return pd.DataFrame(linhas)


# ============================================================
# 6. VARIÁVEIS DE INTERESSE
# ============================================================

variaveis = [
    "sem_prescricao_medica",
    "uso_antes_prova",
    "sono_alterado",
    "sono_menos_4h",
    "dificuldade_dormir",
    "pressao_alta",
    "necessidade_apoio",
    "gap_assistencial",
    "qualquer_estimulante_cotidiano",
    "efeito_concentracao",
    "efeito_ansiedade",
    "efeito_sono",
    "efeito_energia",
    "efeito_insonia",
    "efeito_taquicardia",
    "efeito_humor",
    "qualquer_efeito_adverso"
]


tabelas = []

for var in variaveis:

    tab = tabela_binaria(var)

    tabelas.append(tab)


resultado_descritivo = pd.concat(
    tabelas,
    ignore_index=True
)


# ============================================================
# 7. IMPRIMIR PRINCIPAIS RESULTADOS
# ============================================================

principais = [
    "sem_prescricao_medica",
    "uso_antes_prova",
    "sono_alterado",
    "pressao_alta",
    "qualquer_efeito_adverso"
]


for var in principais:

    print("\n" + "=" * 110)
    print(var.upper())
    print("=" * 110)

    temp = resultado_descritivo[
        resultado_descritivo["Variavel"] == var
    ]

    for _, row in temp.iterrows():

        print(
            f"{row['Grupo']:40s} "
            f"{int(row['N_positivo']):2d}/"
            f"{int(row['N_valido']):2d} "
            f"({row['Percentual']:.1f}%)"
        )


# ============================================================
# 8. TESTES ENTRE OS TRÊS PRINCIPAIS GRUPOS
#
# Excluímos "Outro/não classificado".
# ============================================================

analise = usuarios[
    usuarios["grupo_farmacologico"].isin([
        "Somente estimulante",
        "Psicofármaco não estimulante",
        "Uso combinado"
    ])
].copy()


testes = []


for var in variaveis:

    dados = analise[
        ["grupo_farmacologico", var]
    ].dropna()

    tabela = pd.crosstab(
        dados["grupo_farmacologico"],
        dados[var]
    )

    if (
        tabela.shape[0] >= 2
        and tabela.shape[1] == 2
    ):

        chi2, p, gl, esperado = chi2_contingency(
            tabela
        )

        n_esperado_baixo = (
            esperado < 5
        ).sum()

        pct_esperado_baixo = (
            n_esperado_baixo
            / esperado.size
            * 100
        )

        testes.append({
            "Variavel": var,
            "N": len(dados),
            "Qui_quadrado": chi2,
            "GL": gl,
            "p": p,
            "Celulas_esperadas_menor_5":
                n_esperado_baixo,
            "Percentual_celulas_menor_5":
                pct_esperado_baixo
        })


testes = pd.DataFrame(testes)


print("\n" + "=" * 110)
print("TESTES GLOBAIS ENTRE GRUPOS FARMACOLÓGICOS")
print("=" * 110)

if len(testes) > 0:

    print(
        testes.to_string(
            index=False,
            formatters={
                "p": "{:.4f}".format,
                "Percentual_celulas_menor_5":
                    "{:.1f}%".format
            }
        )
    )


# ============================================================
# 9. COMPARAÇÃO PRINCIPAL:
# QUALQUER ESTIMULANTE × SEM ESTIMULANTE
# ============================================================

usuarios["qualquer_estimulante"] = (
    usuarios["classe_estimulante"] == 1
).astype(int)


print("\n" + "=" * 110)
print("QUALQUER ESTIMULANTE × SEM ESTIMULANTE")
print("=" * 110)


comparacoes = []


for var in [
    "sem_prescricao_medica",
    "uso_antes_prova",
    "sono_alterado",
    "sono_menos_4h",
    "dificuldade_dormir",
    "pressao_alta",
    "necessidade_apoio",
    "gap_assistencial",
    "qualquer_efeito_adverso",
    "efeito_concentracao",
    "efeito_ansiedade",
    "efeito_energia",
    "efeito_taquicardia"
]:

    dados = usuarios[
        ["qualquer_estimulante", var]
    ].dropna()

    tab = pd.crosstab(
        dados["qualquer_estimulante"],
        dados[var]
    )

    if tab.shape == (2, 2):

        # Fisher é adequado e robusto para células pequenas
        OR, p = fisher_exact(tab)

        n0 = (
            dados["qualquer_estimulante"] == 0
        ).sum()

        n1 = (
            dados["qualquer_estimulante"] == 1
        ).sum()

        p0 = (
            dados.loc[
                dados["qualquer_estimulante"] == 0,
                var
            ].mean()
            * 100
        )

        p1 = (
            dados.loc[
                dados["qualquer_estimulante"] == 1,
                var
            ].mean()
            * 100
        )

        comparacoes.append({
            "Variavel": var,
            "N_sem_estimulante": n0,
            "%_sem_estimulante": p0,
            "N_com_estimulante": n1,
            "%_com_estimulante": p1,
            "OR_bruta": OR,
            "p_Fisher": p
        })


comparacoes = pd.DataFrame(
    comparacoes
)


print(
    comparacoes.to_string(
        index=False,
        formatters={
            "%_sem_estimulante":
                "{:.1f}%".format,

            "%_com_estimulante":
                "{:.1f}%".format,

            "OR_bruta":
                "{:.3f}".format,

            "p_Fisher":
                "{:.4f}".format
        }
    )
)


# ============================================================
# 10. ESTRESSE MÉDIO POR GRUPO
# ============================================================

print("\n" + "=" * 110)
print("ESTRESSE POR GRUPO FARMACOLÓGICO")
print("=" * 110)

estresse_grupo = (
    usuarios
    .groupby(
        "grupo_farmacologico"
    )["estresse_ord"]
    .agg([
        "count",
        "mean",
        "std",
        "median"
    ])
    .reindex(ordem_grupos)
)


print(
    estresse_grupo.to_string(
        float_format=lambda x: f"{x:.2f}"
    )
)


# ============================================================
# 11. PRESSÃO ACADÊMICA MÉDIA POR GRUPO
# ============================================================

print("\n" + "=" * 110)
print("PRESSÃO POR DESEMPENHO POR GRUPO")
print("=" * 110)

pressao_grupo = (
    usuarios
    .groupby(
        "grupo_farmacologico"
    )["pressao_ord"]
    .agg([
        "count",
        "mean",
        "std",
        "median"
    ])
    .reindex(ordem_grupos)
)


print(
    pressao_grupo.to_string(
        float_format=lambda x: f"{x:.2f}"
    )
)


# ============================================================
# 12. SALVAR RESULTADOS
# ============================================================

with pd.ExcelWriter(
    SAIDA,
    engine="openpyxl"
) as writer:

    resultado_descritivo.to_excel(
        writer,
        sheet_name="Descritivo_grupos",
        index=False
    )

    testes.to_excel(
        writer,
        sheet_name="Testes_globais",
        index=False
    )

    comparacoes.to_excel(
        writer,
        sheet_name="Estimulante_vs_outros",
        index=False
    )

    estresse_grupo.to_excel(
        writer,
        sheet_name="Estresse_grupos"
    )

    pressao_grupo.to_excel(
        writer,
        sheet_name="Pressao_grupos"
    )


print("\n" + "=" * 110)
print("ARQUIVO SALVO")
print("=" * 110)

print(SAIDA)

print("\nAnálise concluída.")