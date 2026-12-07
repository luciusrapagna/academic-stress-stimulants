import pandas as pd
from pathlib import Path

# ============================================================
# CAMINHOS
# ============================================================

BASE = Path(__file__).resolve().parent.parent

arquivo = (
    BASE
    / "dados"
    / "Informações de contato (respostas).xlsx"
)

df = pd.read_excel(arquivo)


# ============================================================
# INFORMAÇÕES GERAIS
# ============================================================

print("\n" + "=" * 110)
print("EXPLORAÇÃO COMPLETA DO QUESTIONÁRIO")
print("=" * 110)

print(f"\nNúmero de participantes: {len(df)}")
print(f"Número de variáveis: {len(df.columns)}")


# ============================================================
# TODAS AS PERGUNTAS
# ============================================================

for i, coluna in enumerate(df.columns, start=1):

    serie = df[coluna]

    validos = serie.notna().sum()
    ausentes = serie.isna().sum()
    unicos = serie.nunique(dropna=True)

    print("\n")
    print("=" * 110)
    print(f"VARIÁVEL {i}")
    print("=" * 110)

    print(f"\nPERGUNTA:")
    print(coluna)

    print(
        f"\nVálidos: {validos} | "
        f"Ausentes: {ausentes} | "
        f"Categorias/valores únicos: {unicos}"
    )

    print("\nRESPOSTAS:")

    # Se houver até 30 respostas diferentes,
    # mostramos todas as frequências.
    if unicos <= 30:

        freq = (
            serie
            .value_counts(dropna=False)
            .reset_index()
        )

        freq.columns = [
            "Resposta",
            "n"
        ]

        freq["%"] = (
            freq["n"]
            / len(df)
            * 100
        )

        for _, linha in freq.iterrows():

            print(
                f'{str(linha["Resposta"]):60s} '
                f'n={int(linha["n"]):3d} '
                f'({linha["%"]:.1f}%)'
            )

    else:

        print(
            "Mais de 30 valores diferentes. "
            "Exibindo os 20 mais frequentes:"
        )

        freq = (
            serie
            .value_counts(dropna=False)
            .head(20)
        )

        print(freq.to_string())


# ============================================================
# RESUMO DAS VARIÁVEIS
# ============================================================

resumo = []

for i, coluna in enumerate(df.columns, start=1):

    resumo.append({
        "Numero": i,
        "Pergunta": coluna,
        "N_valido": df[coluna].notna().sum(),
        "N_ausente": df[coluna].isna().sum(),
        "Valores_unicos": df[coluna].nunique(dropna=True)
    })


resumo = pd.DataFrame(resumo)


# ============================================================
# SALVAR RESUMO
# ============================================================

PASTA = BASE / "tabelas"

PASTA.mkdir(
    parents=True,
    exist_ok=True
)

saida = (
    PASTA
    / "estrutura_questionario.csv"
)

resumo.to_csv(
    saida,
    index=False,
    encoding="utf-8-sig"
)


print("\n" + "=" * 110)
print("RESUMO DAS VARIÁVEIS")
print("=" * 110)

print(
    resumo.to_string(
        index=False
    )
)

print("\nArquivo salvo em:")
print(saida)