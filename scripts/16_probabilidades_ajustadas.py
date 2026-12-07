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
    return np.nan

dados["periodo_grupo"] = (
    dados["periodo_num"]
    .apply(agrupar_periodo)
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
# PROBABILIDADES MARGINAIS AJUSTADAS
# ============================================================

niveis = {
    1: "Baixo",
    2: "Moderado",
    3: "Alto",
    4: "Muito alto"
}

resultados = []

for valor, nome in niveis.items():

    temp = dados.copy()

    # Todos recebem temporariamente o mesmo nível de estresse
    temp["estresse"] = valor

    probabilidades = modelo.predict(temp)

    prob_media = probabilidades.mean()

    resultados.append({
        "Estresse": nome,
        "Probabilidade_ajustada": prob_media
    })

ajustadas = pd.DataFrame(resultados)

# ============================================================
# PROPORÇÕES OBSERVADAS
# ============================================================

observadas = (
    dados
    .groupby(col_estresse, observed=True)["uso"]
    .agg(["count", "sum", "mean"])
    .reset_index()
)

observadas["Estresse"] = observadas[col_estresse]

# ============================================================
# JUNTAR RESULTADOS
# ============================================================

final = ajustadas.merge(
    observadas[
        ["Estresse", "count", "sum", "mean"]
    ],
    on="Estresse",
    how="left"
)

final["Observado_pct"] = final["mean"] * 100

final["Ajustado_pct"] = (
    final["Probabilidade_ajustada"] * 100
)

final = final[
    [
        "Estresse",
        "count",
        "sum",
        "Observado_pct",
        "Ajustado_pct"
    ]
]

# ============================================================
# RESULTADOS
# ============================================================

print("\n" + "=" * 85)
print("PROBABILIDADE DE USO SEGUNDO NÍVEL DE ESTRESSE")
print("=" * 85)

print(
    final.to_string(
        index=False,
        formatters={
            "Observado_pct": "{:.1f}%".format,
            "Ajustado_pct": "{:.1f}%".format
        }
    )
)

# ============================================================
# DIFERENÇA ENTRE EXTREMOS
# ============================================================

baixo = final.loc[
    final["Estresse"] == "Baixo",
    "Ajustado_pct"
].iloc[0]

muito_alto = final.loc[
    final["Estresse"] == "Muito alto",
    "Ajustado_pct"
].iloc[0]

print("\n" + "=" * 85)
print("CONTRASTE BAIXO × MUITO ALTO")
print("=" * 85)

print(
    f"Probabilidade ajustada - Baixo: "
    f"{baixo:.1f}%"
)

print(
    f"Probabilidade ajustada - Muito alto: "
    f"{muito_alto:.1f}%"
)

print(
    f"Diferença absoluta: "
    f"{muito_alto - baixo:.1f} pontos percentuais"
)