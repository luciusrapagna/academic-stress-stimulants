import pandas as pd
import numpy as np
import re
import unicodedata
from pathlib import Path


# ============================================================
# 1. CAMINHOS
# ============================================================

BASE = Path(__file__).resolve().parent.parent

ARQUIVO = (
    BASE
    / "dados"
    / "Informações de contato (respostas).xlsx"
)

SAIDA = (
    BASE
    / "dados"
    / "banco_analitico_expandido.xlsx"
)

TABELA_RESUMO = (
    BASE
    / "tabelas"
    / "resumo_variaveis_expandidas.csv"
)

BASE.joinpath("dados").mkdir(parents=True, exist_ok=True)
BASE.joinpath("tabelas").mkdir(parents=True, exist_ok=True)

df = pd.read_excel(ARQUIVO)


# ============================================================
# 2. LOCALIZAR COLUNAS PELO NÚMERO DA PERGUNTA
# ============================================================

def localizar(numero):

    candidatos = [
        c for c in df.columns
        if str(c).strip().startswith(f"{numero}.")
    ]

    if len(candidatos) != 1:
        raise ValueError(
            f"Pergunta {numero}: "
            f"encontradas {len(candidatos)} colunas: {candidatos}"
        )

    return candidatos[0]


q10 = localizar(10)
q11 = localizar(11)
q12 = localizar(12)
q13 = localizar(13)
q14 = localizar(14)
q15 = localizar(15)
q16 = localizar(16)
q17 = localizar(17)
q18 = localizar(18)
q19 = localizar(19)
q20 = localizar(20)
q21 = localizar(21)
q22 = localizar(22)
q23 = localizar(23)
q24 = localizar(24)
q25 = localizar(25)
q26 = localizar(26)
q27 = localizar(27)
q28 = localizar(28)
q29 = localizar(29)
q30 = localizar(30)
q31 = localizar(31)


# ============================================================
# 3. NORMALIZAÇÃO DE TEXTO
# ============================================================

def normalizar(x):

    if pd.isna(x):
        return ""

    x = str(x).lower().strip()

    x = unicodedata.normalize("NFKD", x)

    x = "".join(
        c for c in x
        if not unicodedata.combining(c)
    )

    x = re.sub(r"\s+", " ", x)

    return x


# ============================================================
# 4. FUNÇÃO PARA VARIÁVEIS DE MÚLTIPLA ESCOLHA
#
# Mantém NaN quando a pergunta não foi respondida.
# Isso é importante principalmente para perguntas condicionais.
# ============================================================

def indicador_texto(serie_original, padrao):

    texto = serie_original.apply(normalizar)

    resultado = np.where(
        serie_original.isna(),
        np.nan,
        texto.str.contains(
            padrao,
            regex=True,
            na=False
        ).astype(int)
    )

    return pd.Series(
        resultado,
        index=serie_original.index,
        dtype="float"
    )


# ============================================================
# 5. USO GERAL DE MEDICAMENTOS
# ============================================================

uso_txt = df[q10].apply(normalizar)

df["uso_medicamento"] = np.select(
    [
        uso_txt == "sim",
        uso_txt.str.startswith("nao")
    ],
    [
        1,
        0
    ],
    default=np.nan
)


# ============================================================
# 6. MEDICAMENTOS — TEXTO NORMALIZADO
# ============================================================

med = df[q11].apply(normalizar)


# ============================================================
# 7. MEDICAMENTOS ESPECÍFICOS
# ============================================================

# ------------------------------------------------------------
# Estimulantes
# ------------------------------------------------------------

df["med_metilfenidato"] = indicador_texto(
    df[q11],
    r"ritalina|metilfenidato|concerta"
)

df["med_lisdexanfetamina"] = indicador_texto(
    df[q11],
    r"venvanse|lisdexanfetamina"
)


# ------------------------------------------------------------
# Benzodiazepínicos
# ------------------------------------------------------------

df["med_alprazolam"] = indicador_texto(
    df[q11],
    r"alprazolam|frontal"
)

df["med_diazepam"] = indicador_texto(
    df[q11],
    r"diazepam|valium"
)

df["med_clonazepam"] = indicador_texto(
    df[q11],
    r"clonazepam|rivotril"
)


# ------------------------------------------------------------
# Antidepressivos
# ------------------------------------------------------------

df["med_fluoxetina"] = indicador_texto(
    df[q11],
    r"fluoxetina|prozac"
)

df["med_escitalopram"] = indicador_texto(
    df[q11],
    r"escitalopram|escitalopran"
)

df["med_sertralina"] = indicador_texto(
    df[q11],
    r"sertralina|zoloft"
)

df["med_venlafaxina"] = indicador_texto(
    df[q11],
    r"venlafaxina"
)

df["med_imipramina"] = indicador_texto(
    df[q11],
    r"imipramina"
)

df["med_bupropiona"] = indicador_texto(
    df[q11],
    r"bupropiona"
)


# ------------------------------------------------------------
# Ansiolítico não benzodiazepínico
# ------------------------------------------------------------

df["med_buspirona"] = indicador_texto(
    df[q11],
    r"ansitec|buspirona"
)


# ------------------------------------------------------------
# Hipnótico
# ------------------------------------------------------------

df["med_zolpidem"] = indicador_texto(
    df[q11],
    r"zolpidem"
)


# ------------------------------------------------------------
# Antipsicótico
# ------------------------------------------------------------

df["med_quetiapina"] = indicador_texto(
    df[q11],
    r"quetiapina"
)


# ------------------------------------------------------------
# Estabilizador do humor
# ------------------------------------------------------------

df["med_litio"] = indicador_texto(
    df[q11],
    r"litio"
)


# ------------------------------------------------------------
# Canabinoide
# ------------------------------------------------------------

df["med_canabidiol"] = indicador_texto(
    df[q11],
    r"canabidiol|cbd"
)


# ============================================================
# 8. CLASSES FARMACOLÓGICAS
# ============================================================

def qualquer_coluna(colunas):

    bloco = df[colunas]

    resultado = bloco.max(
        axis=1,
        skipna=True
    )

    # Se todas as colunas forem NaN, resultado também deve ser NaN
    todas_nan = bloco.isna().all(axis=1)

    resultado.loc[todas_nan] = np.nan

    return resultado


df["classe_estimulante"] = qualquer_coluna([
    "med_metilfenidato",
    "med_lisdexanfetamina"
])


df["classe_benzodiazepinico"] = qualquer_coluna([
    "med_alprazolam",
    "med_diazepam",
    "med_clonazepam"
])


df["classe_antidepressivo"] = qualquer_coluna([
    "med_fluoxetina",
    "med_escitalopram",
    "med_sertralina",
    "med_venlafaxina",
    "med_imipramina",
    "med_bupropiona"
])


df["classe_ansiolitico_nao_benzo"] = qualquer_coluna([
    "med_buspirona"
])


df["classe_hipnotico"] = qualquer_coluna([
    "med_zolpidem"
])


df["classe_antipsicotico"] = qualquer_coluna([
    "med_quetiapina"
])


df["classe_estabilizador_humor"] = qualquer_coluna([
    "med_litio"
])


df["classe_canabinoide"] = qualquer_coluna([
    "med_canabidiol"
])


# ============================================================
# 9. NÚMERO DE CLASSES FARMACOLÓGICAS
# ============================================================

classes = [
    "classe_estimulante",
    "classe_benzodiazepinico",
    "classe_antidepressivo",
    "classe_ansiolitico_nao_benzo",
    "classe_hipnotico",
    "classe_antipsicotico",
    "classe_estabilizador_humor",
    "classe_canabinoide"
]


df["numero_classes"] = np.where(
    df[q11].notna(),
    df[classes].fillna(0).sum(axis=1),
    np.nan
)


# ============================================================
# 10. USO DE MÚLTIPLAS CLASSES
# ============================================================

df["multiclasse"] = np.where(
    df["uso_medicamento"] == 1,
    (
        df["numero_classes"] >= 2
    ).astype(int),
    np.nan
)


# ============================================================
# 11. PERFIL FARMACOLÓGICO
# ============================================================

def criar_perfil(row):

    if row["uso_medicamento"] != 1:
        return np.nan

    estimulante = (
        row["classe_estimulante"] == 1
    )

    outro_psicofarmaco = any([
        row["classe_benzodiazepinico"] == 1,
        row["classe_antidepressivo"] == 1,
        row["classe_ansiolitico_nao_benzo"] == 1,
        row["classe_hipnotico"] == 1,
        row["classe_antipsicotico"] == 1,
        row["classe_estabilizador_humor"] == 1,
        row["classe_canabinoide"] == 1
    ])

    if estimulante and outro_psicofarmaco:
        return "Estimulante + outro psicofármaco"

    elif estimulante:
        return "Somente estimulante"

    elif outro_psicofarmaco:
        return "Psicofármaco não estimulante"

    else:
        return "Outro/não classificado"


df["perfil_farmacologico"] = df.apply(
    criar_perfil,
    axis=1
)


# ============================================================
# 12. COMO COMEÇOU A UTILIZAR
# ============================================================

inicio = df[q12].apply(normalizar)

df["inicio_orientacao_medica"] = np.where(
    df[q12].isna(),
    np.nan,
    inicio.str.contains(
        r"orientacao medica",
        regex=True
    ).astype(int)
)

df["inicio_colegas_amigos"] = np.where(
    df[q12].isna(),
    np.nan,
    inicio.str.contains(
        r"colegas|amigos",
        regex=True
    ).astype(int)
)

df["inicio_conta_propria"] = np.where(
    df[q12].isna(),
    np.nan,
    inicio.str.contains(
        r"eu mesma|indicacao propria|conta propria",
        regex=True
    ).astype(int)
)


# ============================================================
# 13. TEMPO DE USO
# ============================================================

tempo = df[q13].apply(normalizar)

df["tempo_uso_ord"] = tempo.map({
    "menos de 1 ano": 1,
    "ate 5 anos": 2,
    "ate 10 anos": 3,
    "mais de 10 anos": 4
})


# ============================================================
# 14. FREQUÊNCIA DE USO
# ============================================================

frequencia = df[q14].apply(normalizar)

df["frequencia_uso_ord"] = frequencia.map({
    "raramente": 1,
    "mensalmente": 2,
    "semanalmente": 3,
    "diariamente": 4
})


# ============================================================
# 15. USO ANTES DE PROVAS
# ============================================================

antes_prova = df[q15].apply(normalizar)

df["uso_antes_prova_ord"] = antes_prova.map({
    "nao": 0,
    "as vezes": 1,
    "sim": 2
})


df["uso_antes_prova"] = antes_prova.map({
    "nao": 0,
    "as vezes": 1,
    "sim": 1
})


# ============================================================
# 16. PRESCRIÇÃO MÉDICA
# ============================================================

prescricao = df[q16].apply(normalizar)

df["prescricao_medica"] = prescricao.map({
    "sim": 1,
    "nao": 0
})


df["sem_prescricao_medica"] = np.where(
    df["prescricao_medica"].isna(),
    np.nan,
    1 - df["prescricao_medica"]
)


# ============================================================
# 17. ESPECIALIDADE / TIPO DE ATENDIMENTO
# ============================================================

especialidade = df[q17].apply(normalizar)

df["prescricao_psiquiatra"] = indicador_texto(
    df[q17],
    r"psiquiatra"
)

df["prescricao_neurologista"] = indicador_texto(
    df[q17],
    r"neurologista"
)

df["prescricao_clinico"] = indicador_texto(
    df[q17],
    r"clinico geral"
)

df["atendimento_particular"] = indicador_texto(
    df[q17],
    r"particular"
)

df["atendimento_sus"] = indicador_texto(
    df[q17],
    r"sus"
)


# ============================================================
# 18. EFEITOS PERCEBIDOS
# ============================================================

df["efeito_concentracao"] = indicador_texto(
    df[q18],
    r"melhora da concentracao"
)

df["efeito_ansiedade"] = indicador_texto(
    df[q18],
    r"reducao da ansiedade"
)

df["efeito_sono"] = indicador_texto(
    df[q18],
    r"melhor qualidade do sono"
)

df["efeito_energia"] = indicador_texto(
    df[q18],
    r"aumento da disposicao|aumento da disposicao/energia"
)

df["efeito_insonia"] = indicador_texto(
    df[q18],
    r"insonia"
)

df["efeito_taquicardia"] = indicador_texto(
    df[q18],
    r"taquicardia|palpit"
)

df["efeito_humor"] = indicador_texto(
    df[q18],
    r"alteracoes de humor"
)

df["efeito_nenhum"] = indicador_texto(
    df[q18],
    r"nao percebi efeitos"
)


df["qualquer_efeito_adverso"] = qualquer_coluna([
    "efeito_insonia",
    "efeito_taquicardia",
    "efeito_humor"
])


# ============================================================
# 19. ESTRESSE ACADÊMICO
# ============================================================

df["estresse_ord"] = df[q19].map({
    "Baixo": 1,
    "Moderado": 2,
    "Alto": 3,
    "Muito alto": 4
})


# ============================================================
# 20. PERCEPÇÃO DE INFLUÊNCIA DO CURSO NO USO
# ============================================================

influencia = df[q20].apply(normalizar)

df["percepcao_influencia_ord"] = influencia.map({
    "nao": 0,
    "talvez": 1,
    "sim": 2
})


# ============================================================
# 21. SONO
# ============================================================

sono = df[q21].apply(normalizar)

df["sono_alterado"] = np.where(
    df[q21].isna(),
    np.nan,
    np.where(
        sono.str.contains(
            r"durmo normalmente",
            regex=True
        ),
        0,
        1
    )
)


df["sono_menos_4h"] = np.where(
    df[q21].isna(),
    np.nan,
    sono.str.contains(
        r"menos de 4h",
        regex=True
    ).astype(int)
)


df["dificuldade_dormir"] = np.where(
    df[q21].isna(),
    np.nan,
    sono.str.contains(
        r"dificuldade para dormir",
        regex=True
    ).astype(int)
)


df["sono_menos_horas"] = np.where(
    df[q21].isna(),
    np.nan,
    sono.str.contains(
        r"durmo menos horas",
        regex=True
    ).astype(int)
)


# ============================================================
# 22. FATORES ACADÊMICOS PERCEBIDOS
# ============================================================

df["fator_carga_estudos"] = indicador_texto(
    df[q22],
    r"alta carga de estudos"
)

df["fator_estresse"] = indicador_texto(
    df[q22],
    r"estresse academico"
)

df["fator_privacao_sono"] = indicador_texto(
    df[q22],
    r"privacao de sono"
)

df["fator_plantoes"] = indicador_texto(
    df[q22],
    r"plantoes ou estagios"
)

df["fator_pressao_desempenho"] = indicador_texto(
    df[q22],
    r"pressao por desempenho"
)


# ============================================================
# 23. CONHECE COLEGAS QUE UTILIZAM
# ============================================================

colegas = df[q23].apply(normalizar)

df["conhece_colegas_uso"] = colegas.map({
    "nao": 0,
    "nao sei": np.nan,
    "sim": 1
})


# ============================================================
# 24. PERCEPÇÃO DA FREQUÊNCIA ENTRE ESTUDANTES
# ============================================================

percepcao = df[q24].apply(normalizar)

df["percepcao_uso_comum_ord"] = percepcao.map({
    "raro": 0,
    "pouco comum": 1,
    "relativamente comum": 2,
    "muito comum": 3
})


# ============================================================
# 25. HORAS DE ESTUDO
# ============================================================

horas = df[q25].apply(normalizar)

df["horas_estudo_ord"] = horas.map({
    "menos de 2 horas": 1,
    "entre 2 e 4 horas": 2,
    "entre 4 e 6 horas": 3,
    "mais de 6 horas": 4
})


# ============================================================
# 26. ESTIMULANTES NÃO MEDICAMENTOSOS
# ============================================================

df["consome_cafe"] = indicador_texto(
    df[q26],
    r"cafe"
)

df["consome_energetico"] = indicador_texto(
    df[q26],
    r"bebidas energeticas"
)

df["consome_cafeina_capsula"] = indicador_texto(
    df[q26],
    r"cafeina em capsula"
)

df["consome_cha_estimulante"] = indicador_texto(
    df[q26],
    r"cha estimulante"
)

df["nao_consume_estimulante"] = indicador_texto(
    df[q26],
    r"nao consumo estimulantes"
)


df["qualquer_estimulante_cotidiano"] = qualquer_coluna([
    "consome_cafe",
    "consome_energetico",
    "consome_cafeina_capsula",
    "consome_cha_estimulante"
])


# ============================================================
# 27. NECESSIDADE DE APOIO PSICOLÓGICO
# ============================================================

apoio = df[q27].apply(normalizar)

df["necessidade_apoio"] = apoio.map({
    "sim": 1,
    "nao": 0,
    "prefiro nao responder": np.nan
})


# ============================================================
# 28. PROCURA POR AJUDA PROFISSIONAL
# ============================================================

ajuda = df[q28].apply(normalizar)

df["procurou_ajuda"] = np.where(
    df[q28].isna(),
    np.nan,
    np.where(
        ajuda.str.contains(
            r"nao procurei ajuda profissional",
            regex=True
        ),
        0,
        1
    )
)


# ============================================================
# 29. GAP ASSISTENCIAL
#
# Necessitou apoio psicológico, mas não procurou ajuda.
# ============================================================

df["gap_assistencial"] = np.where(
    (
        df["necessidade_apoio"] == 1
    )
    &
    (
        df["procurou_ajuda"] == 0
    ),
    1,
    np.where(
        df["necessidade_apoio"].notna()
        &
        df["procurou_ajuda"].notna(),
        0,
        np.nan
    )
)


# ============================================================
# 30. IMPACTO DO CURSO NA SAÚDE MENTAL
# ============================================================

impacto = df[q29].apply(normalizar)

df["impacto_saude_mental_ord"] = impacto.map({
    "nao": 0,
    "talvez": 1,
    "sim": 2
})


df["impacto_saude_mental_sim"] = impacto.map({
    "nao": 0,
    "talvez": 0,
    "sim": 1
})


# ============================================================
# 31. SUBSTÂNCIAS PSICOATIVAS
# ============================================================

df["substancia_alcool"] = indicador_texto(
    df[q30],
    r"alcool"
)

df["substancia_tabaco"] = indicador_texto(
    df[q30],
    r"tabaco|cigarro eletronico"
)

df["substancia_anfetamina_sem_prescricao"] = indicador_texto(
    df[q30],
    r"anfetaminas sem prescricao"
)

df["substancia_cannabis"] = indicador_texto(
    df[q30],
    r"cannabis"
)

df["substancia_lsd"] = indicador_texto(
    df[q30],
    r"\blsd\b"
)


# ============================================================
# 32. PRESSÃO POR ALTO DESEMPENHO
# ============================================================

pressao = df[q31].apply(normalizar)

df["pressao_ord"] = pressao.map({
    "nunca": 0,
    "raramente": 1,
    "as vezes": 2,
    "frequentemente": 3,
    "sempre": 4
})


df["pressao_alta"] = np.where(
    df["pressao_ord"].isna(),
    np.nan,
    (
        df["pressao_ord"] >= 3
    ).astype(int)
)


# ============================================================
# 33. IDENTIFICAR MEDICAMENTOS NÃO CLASSIFICADOS
# ============================================================

df["medicamento_nao_classificado"] = np.where(
    (
        df["uso_medicamento"] == 1
    )
    &
    (
        df["numero_classes"] == 0
    ),
    1,
    0
)


# ============================================================
# 34. RESUMO — VARIÁVEIS BINÁRIAS
# ============================================================

variaveis_binarias = [
    "uso_medicamento",

    "classe_estimulante",
    "classe_benzodiazepinico",
    "classe_antidepressivo",
    "classe_ansiolitico_nao_benzo",
    "classe_hipnotico",
    "classe_antipsicotico",
    "classe_estabilizador_humor",
    "classe_canabinoide",

    "multiclasse",

    "prescricao_medica",
    "sem_prescricao_medica",

    "uso_antes_prova",

    "sono_alterado",
    "sono_menos_4h",
    "dificuldade_dormir",
    "sono_menos_horas",

    "pressao_alta",

    "necessidade_apoio",
    "procurou_ajuda",
    "gap_assistencial",

    "qualquer_estimulante_cotidiano",

    "substancia_alcool",
    "substancia_tabaco",
    "substancia_anfetamina_sem_prescricao",
    "substancia_cannabis",
    "substancia_lsd",

    "efeito_concentracao",
    "efeito_ansiedade",
    "efeito_sono",
    "efeito_energia",
    "efeito_insonia",
    "efeito_taquicardia",
    "efeito_humor",
    "qualquer_efeito_adverso"
]


resumo = []

for var in variaveis_binarias:

    validos = int(
        df[var]
        .notna()
        .sum()
    )

    positivos = int(
        (df[var] == 1)
        .sum()
    )

    percentual = (
        positivos / validos * 100
        if validos > 0
        else np.nan
    )

    resumo.append({
        "Variavel": var,
        "N_valido": validos,
        "N_positivo": positivos,
        "Percentual": percentual
    })


resumo = pd.DataFrame(resumo)


# ============================================================
# 35. RESUMO ESPECÍFICO ENTRE USUÁRIOS DE MEDICAMENTOS
# ============================================================

usuarios = df[
    df["uso_medicamento"] == 1
].copy()

resumo_usuarios = []

vars_usuarios = [
    "classe_estimulante",
    "classe_benzodiazepinico",
    "classe_antidepressivo",
    "classe_ansiolitico_nao_benzo",
    "classe_hipnotico",
    "classe_antipsicotico",
    "classe_estabilizador_humor",
    "classe_canabinoide",
    "multiclasse",
    "prescricao_medica",
    "sem_prescricao_medica",
    "uso_antes_prova",
    "efeito_concentracao",
    "efeito_ansiedade",
    "efeito_sono",
    "efeito_energia",
    "efeito_insonia",
    "efeito_taquicardia",
    "efeito_humor",
    "qualquer_efeito_adverso"
]


for var in vars_usuarios:

    validos = int(
        usuarios[var]
        .notna()
        .sum()
    )

    positivos = int(
        (usuarios[var] == 1)
        .sum()
    )

    percentual = (
        positivos / validos * 100
        if validos > 0
        else np.nan
    )

    resumo_usuarios.append({
        "Variavel": var,
        "N_valido": validos,
        "N_positivo": positivos,
        "Percentual": percentual
    })


resumo_usuarios = pd.DataFrame(
    resumo_usuarios
)


# ============================================================
# 36. RESULTADOS — PERFIL FARMACOLÓGICO
# ============================================================

print("\n" + "=" * 110)
print("PERFIL FARMACOLÓGICO ENTRE USUÁRIOS")
print("=" * 110)

perfil_freq = (
    usuarios["perfil_farmacologico"]
    .value_counts(
        dropna=False
    )
)

for categoria, n in perfil_freq.items():

    pct = (
        n / len(usuarios) * 100
    )

    print(
        f"{str(categoria):40s} "
        f"n={n:3d} "
        f"({pct:.1f}%)"
    )


# ============================================================
# 37. RESULTADOS — CLASSES FARMACOLÓGICAS
# ============================================================

print("\n" + "=" * 110)
print("CLASSES FARMACOLÓGICAS ENTRE OS 78 USUÁRIOS")
print("=" * 110)

for var in classes:

    n = int(
        (usuarios[var] == 1)
        .sum()
    )

    pct = (
        n / len(usuarios) * 100
    )

    print(
        f"{var:40s} "
        f"n={n:3d} "
        f"({pct:.1f}%)"
    )


# ============================================================
# 38. RESULTADOS — RESUMO GERAL
# ============================================================

print("\n" + "=" * 110)
print("RESUMO GERAL DAS VARIÁVEIS")
print("=" * 110)

print(
    resumo.to_string(
        index=False,
        formatters={
            "Percentual": "{:.1f}%".format
        }
    )
)


# ============================================================
# 39. RESULTADOS — SOMENTE USUÁRIOS
# ============================================================

print("\n" + "=" * 110)
print("RESUMO ENTRE USUÁRIOS DE MEDICAMENTOS")
print("=" * 110)

print(
    resumo_usuarios.to_string(
        index=False,
        formatters={
            "Percentual": "{:.1f}%".format
        }
    )
)


# ============================================================
# 40. MEDICAMENTOS NÃO CLASSIFICADOS
# ============================================================

print("\n" + "=" * 110)
print("MEDICAMENTOS NÃO CLASSIFICADOS")
print("=" * 110)

nao_classificados = df.loc[
    (
        df["uso_medicamento"] == 1
    )
    &
    (
        df["numero_classes"] == 0
    ),
    q11
]

if len(nao_classificados) == 0:

    print(
        "Nenhum medicamento não classificado."
    )

else:

    print(
        nao_classificados
        .value_counts(
            dropna=False
        )
        .to_string()
    )


# ============================================================
# 41. AUDITORIA DE INCONSISTÊNCIAS
# ============================================================

print("\n" + "=" * 110)
print("AUDITORIA DE CONSISTÊNCIA")
print("=" * 110)

print(
    f"N total: {len(df)}"
)

print(
    f"Uso de medicamento = Sim: "
    f"{int((df['uso_medicamento'] == 1).sum())}"
)

print(
    f"Uso de medicamento = Não: "
    f"{int((df['uso_medicamento'] == 0).sum())}"
)

print(
    f"Uso de medicamento ausente: "
    f"{int(df['uso_medicamento'].isna().sum())}"
)

print(
    f"Resposta preenchida na pergunta 11: "
    f"{int(df[q11].notna().sum())}"
)

print(
    f"Usuários sem medicamento informado: "
    f"{int(((df['uso_medicamento'] == 1) & df[q11].isna()).sum())}"
)

print(
    f"Não usuários com medicamento informado: "
    f"{int(((df['uso_medicamento'] == 0) & df[q11].notna()).sum())}"
)

print(
    f"Usuários com ≥2 classes: "
    f"{int((usuarios['multiclasse'] == 1).sum())}"
)

print(
    f"Usuários com medicamento não classificado: "
    f"{int((usuarios['numero_classes'] == 0).sum())}"
)


# ============================================================
# 42. SALVAR ARQUIVOS
# ============================================================

with pd.ExcelWriter(
    SAIDA,
    engine="openpyxl"
) as writer:

    df.to_excel(
        writer,
        sheet_name="Banco_analitico",
        index=False
    )

    resumo.to_excel(
        writer,
        sheet_name="Resumo_geral",
        index=False
    )

    resumo_usuarios.to_excel(
        writer,
        sheet_name="Resumo_usuarios",
        index=False
    )


resumo.to_csv(
    TABELA_RESUMO,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 43. FINAL
# ============================================================

print("\n" + "=" * 110)
print("ARQUIVOS SALVOS")
print("=" * 110)

print(SAIDA)
print(TABELA_RESUMO)

print("\nAnálise concluída.")