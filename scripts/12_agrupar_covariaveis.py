import pandas as pd
from pathlib import Path

# ============================================================
# CAMINHOS
# ============================================================

BASE = Path(__file__).resolve().parent.parent
ARQUIVO = BASE / "dados" / "Informações de contato (respostas).xlsx"

df = pd.read_excel(ARQUIVO)

col_uso = "10. Você já fez uso de medicamentos calmantes ou estimulantes?"
col_estresse = (
    "19. Como você classificaria seu nível de estresse relacionado ao curso?"
)

# ============================================================
# AMOSTRA ANALÍTICA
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

# ============================================================
# AGRUPAMENTO DA IDADE
# ============================================================

mapa_idade = {
    "18 - 20": "18–20",
    "21 - 30": "21–30",
    "31 - 40": "31 ou mais",
    "41 - 50": "31 ou mais",
    "Acima dos 51": "31 ou mais"
}

dados["idade_grupo"] = (
    dados["1. Faixa etária"]
    .map(mapa_idade)
)

# ============================================================
# AGRUPAMENTO DO PERÍODO
# ============================================================

col_periodo = "8. Em qual período do curso você está atualmente?"

dados["periodo_num"] = pd.to_numeric(
    dados[col_periodo],
    errors="coerce"
)

def agrupar_periodo(x):

    if pd.isna(x):
        return pd.NA

    if 1 <= x <= 3:
        return "1º–3º"

    elif 4 <= x <= 6:
        return "4º–6º"

    elif 7 <= x <= 10:
        return "7º–10º"

    return pd.NA

dados["periodo_grupo"] = (
    dados["periodo_num"]
    .apply(agrupar_periodo)
)

# ============================================================
# FUNÇÃO PARA RESUMIR
# ============================================================

def mostrar_resumo(variavel, titulo):

    print("\n" + "=" * 75)
    print(titulo)
    print("=" * 75)

    resumo = (
        dados
        .groupby(variavel, observed=True)
        .agg(
            n=("uso", "size"),
            usuarios=("uso", "sum"),
            uso_pct=("uso", lambda x: x.mean() * 100),
            estresse_medio=("estresse", "mean")
        )
    )

    print(resumo.round(2))

# ============================================================
# RESULTADOS
# ============================================================

mostrar_resumo(
    "idade_grupo",
    "FAIXA ETÁRIA AGRUPADA"
)

mostrar_resumo(
    "periodo_grupo",
    "PERÍODO AGRUPADO"
)

# ============================================================
# DISTRIBUIÇÃO GERAL
# ============================================================

print("\n" + "=" * 75)
print("DISTRIBUIÇÃO DA IDADE AGRUPADA")
print("=" * 75)

print(dados["idade_grupo"].value_counts())

print("\n" + "=" * 75)
print("DISTRIBUIÇÃO DO PERÍODO AGRUPADO")
print("=" * 75)

print(dados["periodo_grupo"].value_counts())

# ============================================================
# AUSENTES
# ============================================================

print("\n" + "=" * 75)
print("DADOS AUSENTES APÓS RECODIFICAÇÃO")
print("=" * 75)

print(
    "Idade:",
    dados["idade_grupo"].isna().sum()
)

print(
    "Período:",
    dados["periodo_grupo"].isna().sum()
)