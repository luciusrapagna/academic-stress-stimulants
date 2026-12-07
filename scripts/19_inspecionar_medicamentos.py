import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

arquivo = (
    BASE
    / "dados"
    / "Informações de contato (respostas).xlsx"
)

df = pd.read_excel(arquivo)

print("=" * 100)
print("PERGUNTAS 10 A 18 — MEDICAMENTOS")
print("=" * 100)

# As perguntas estão nas colunas do banco.
# Vamos localizar pelo número inicial da pergunta.

for numero in range(10, 19):

    colunas = [
        col for col in df.columns
        if str(col).strip().startswith(f"{numero}.")
    ]

    for coluna in colunas:

        print("\n")
        print("=" * 100)
        print(coluna)
        print("=" * 100)

        frequencias = (
            df[coluna]
            .value_counts(dropna=False)
        )

        print(frequencias.to_string())

print("\n")
print("=" * 100)
print("FIM")
print("=" * 100)