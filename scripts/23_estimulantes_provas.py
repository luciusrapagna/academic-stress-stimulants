import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import fisher_exact
import statsmodels.api as sm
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
    / "analise_estimulantes_provas.xlsx"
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

usuarios["usa_estimulante"] = (
    usuarios["classe_estimulante"] == 1
).astype(int)


print("\n" + "=" * 110)
print("ESTIMULANTES E USO ANTES DE PROVAS")
print("=" * 110)

print(f"\nUsuários de medicamentos: {len(usuarios)}")
print(
    f"Usuários de estimulantes: "
    f"{usuarios['usa_estimulante'].sum()}"
)


# ============================================================
# 3. DESCRITIVO PRINCIPAL
# ============================================================

tab = pd.crosstab(
    usuarios["usa_estimulante"],
    usuarios["uso_antes_prova"],
    margins=True
)

print("\n" + "=" * 110)
print("ESTIMULANTE × USO ANTES DE PROVAS")
print("=" * 110)

print(tab)


# ============================================================
# 4. FISHER
# ============================================================

dados_fisher = usuarios[
    ["usa_estimulante", "uso_antes_prova"]
].dropna()

tab_fisher = pd.crosstab(
    dados_fisher["usa_estimulante"],
    dados_fisher["uso_antes_prova"]
)

OR_fisher, p_fisher = fisher_exact(
    tab_fisher
)

print("\nFisher:")
print(f"OR = {OR_fisher:.3f}")
print(f"p  = {p_fisher:.4f}")


# ============================================================
# 5. MODELO LOGÍSTICO BRUTO
#
# Desfecho: uso antes de provas
# Exposição: uso de estimulante
# ============================================================

m1 = smf.logit(
    "uso_antes_prova ~ usa_estimulante",
    data=usuarios
).fit(disp=False)


# ============================================================
# 6. MODELO + ESTRESSE
# ============================================================

m2 = smf.logit(
    """
    uso_antes_prova
    ~ usa_estimulante
    + estresse_ord
    """,
    data=usuarios
).fit(disp=False)


# ============================================================
# 7. MODELO + ESTRESSE + PRESSÃO
# ============================================================

m3 = smf.logit(
    """
    uso_antes_prova
    ~ usa_estimulante
    + estresse_ord
    + pressao_ord
    """,
    data=usuarios
).fit(disp=False)


# ============================================================
# 8. MODELO PRINCIPAL
#
# Acrescenta alteração do sono.
# Mantemos modelo pequeno devido ao N=78.
# ============================================================

m4 = smf.logit(
    """
    uso_antes_prova
    ~ usa_estimulante
    + estresse_ord
    + pressao_ord
    + sono_alterado
    """,
    data=usuarios
).fit(disp=False)


# ============================================================
# 9. FUNÇÃO PARA EXTRAIR OR
# ============================================================

def extrair_modelo(modelo, nome):

    conf = modelo.conf_int()

    linhas = []

    for var in modelo.params.index:

        beta = modelo.params[var]

        se = modelo.bse[var]

        p = modelo.pvalues[var]

        OR = np.exp(beta)

        LI = np.exp(
            conf.loc[var, 0]
        )

        LS = np.exp(
            conf.loc[var, 1]
        )

        linhas.append({
            "Modelo": nome,
            "Variavel": var,
            "Beta": beta,
            "SE": se,
            "OR": OR,
            "IC95_inf": LI,
            "IC95_sup": LS,
            "p": p,
            "N": int(modelo.nobs),
            "AIC": modelo.aic
        })

    return pd.DataFrame(linhas)


resultados = pd.concat([
    extrair_modelo(
        m1,
        "M1 - bruto"
    ),

    extrair_modelo(
        m2,
        "M2 - + estresse"
    ),

    extrair_modelo(
        m3,
        "M3 - + estresse + pressão"
    ),

    extrair_modelo(
        m4,
        "M4 - + estresse + pressão + sono"
    )
])


# ============================================================
# 10. RESULTADOS DOS MODELOS
# ============================================================

print("\n" + "=" * 110)
print("MODELOS LOGÍSTICOS")
print("=" * 110)


for nome, modelo in [
    ("M1 - bruto", m1),
    ("M2 - + estresse", m2),
    ("M3 - + estresse + pressão", m3),
    ("M4 - + estresse + pressão + sono", m4)
]:

    print("\n" + "-" * 110)
    print(nome)
    print("-" * 110)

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
        f"Pseudo-R² McFadden = "
        f"{modelo.prsquared:.4f}"
    )


# ============================================================
# 11. PROPORÇÕES AJUSTADAS
#
# Predição marginal do modelo final.
# ============================================================

base0 = usuarios[
    [
        "usa_estimulante",
        "estresse_ord",
        "pressao_ord",
        "sono_alterado",
        "uso_antes_prova"
    ]
].dropna().copy()


cenario_sem = base0.copy()
cenario_sem["usa_estimulante"] = 0

cenario_com = base0.copy()
cenario_com["usa_estimulante"] = 1


p_sem = m4.predict(
    cenario_sem
).mean()

p_com = m4.predict(
    cenario_com
).mean()


print("\n" + "=" * 110)
print("PROBABILIDADES MARGINAIS AJUSTADAS")
print("=" * 110)

print(
    f"Sem estimulante: "
    f"{p_sem * 100:.1f}%"
)

print(
    f"Com estimulante: "
    f"{p_com * 100:.1f}%"
)

print(
    f"Diferença ajustada: "
    f"{(p_com - p_sem) * 100:.1f} pontos percentuais"
)


# ============================================================
# 12. ANÁLISE EXPLORATÓRIA SOMENTE ENTRE
# USUÁRIOS DE ESTIMULANTES
# ============================================================

estimulantes = usuarios[
    usuarios["usa_estimulante"] == 1
].copy()


print("\n" + "=" * 110)
print("SOMENTE USUÁRIOS DE ESTIMULANTES")
print("=" * 110)

print(f"N = {len(estimulantes)}")


variaveis_exploratorias = [
    "sem_prescricao_medica",
    "sono_alterado",
    "sono_menos_4h",
    "dificuldade_dormir",
    "pressao_alta",
    "necessidade_apoio",
    "qualquer_estimulante_cotidiano",
    "multiclasse"
]


exploratorio = []


for var in variaveis_exploratorias:

    dados = estimulantes[
        ["uso_antes_prova", var]
    ].dropna()

    tabela = pd.crosstab(
        dados[var],
        dados["uso_antes_prova"]
    )

    if tabela.shape == (2, 2):

        OR, p = fisher_exact(
            tabela
        )

        pct0 = (
            dados.loc[
                dados[var] == 0,
                "uso_antes_prova"
            ].mean()
            * 100
        )

        pct1 = (
            dados.loc[
                dados[var] == 1,
                "uso_antes_prova"
            ].mean()
            * 100
        )

        exploratorio.append({
            "Variavel": var,
            "N": len(dados),
            "%_uso_prova_sem_fator": pct0,
            "%_uso_prova_com_fator": pct1,
            "OR": OR,
            "p_Fisher": p
        })


exploratorio = pd.DataFrame(
    exploratorio
)


print("\nFatores associados ao uso antes de provas")
print("entre usuários de estimulantes:\n")

print(
    exploratorio.to_string(
        index=False,
        formatters={
            "%_uso_prova_sem_fator":
                "{:.1f}%".format,

            "%_uso_prova_com_fator":
                "{:.1f}%".format,

            "OR":
                "{:.3f}".format,

            "p_Fisher":
                "{:.4f}".format
        }
    )
)


# ============================================================
# 13. SALVAR
# ============================================================

with pd.ExcelWriter(
    SAIDA,
    engine="openpyxl"
) as writer:

    resultados.to_excel(
        writer,
        sheet_name="Modelos",
        index=False
    )

    exploratorio.to_excel(
        writer,
        sheet_name="Estimulantes_exploratorio",
        index=False
    )

    tab.to_excel(
        writer,
        sheet_name="Tabela_bruta"
    )


print("\n" + "=" * 110)
print("ARQUIVO SALVO")
print("=" * 110)

print(SAIDA)

print("\nAnálise concluída.")