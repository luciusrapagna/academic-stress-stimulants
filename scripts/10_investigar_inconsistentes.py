import pandas as pd
import unicodedata
from pathlib import Path

# ============================================================
# CAMINHOS
# ============================================================

BASE = Path(__file__).resolve().parent.parent
ARQUIVO = BASE / "dados" / "Informações de contato (respostas).xlsx"

df = pd.read_excel(ARQUIVO)

# ============================================================
# COLUNAS
# ============================================================

col_curso = "7. Qual é o seu curso de graduação?"

colunas_exibir = [
    "1. Faixa etária",
    "2. Gênero",
    "6. Você trabalha para custear seus estudos?",
    "7. Qual é o seu curso de graduação?",
    "8. Em qual período do curso você está atualmente?",
    "9. Você possui alguma formação acadêmica anterior?",
    "10. Você já fez uso de medicamentos calmantes ou estimulantes?",
    "19. Como você classificaria seu nível de estresse relacionado ao curso?"
]

# ============================================================
# IDENTIFICAR OS TRÊS REGISTROS
# ============================================================

valores_problematicos = [
    "9500",
    "Ensino medio completo",
    "3"
]

problemas = df[
    df[col_curso].astype(str).str.strip().isin(valores_problematicos)
].copy()

# ============================================================
# RESULTADOS
# ============================================================

print("\n" + "=" * 90)
print("INVESTIGAÇÃO DOS REGISTROS COM CURSO INCONSISTENTE")
print("=" * 90)

print(f"\nNúmero de registros encontrados: {len(problemas)}")

for i, (_, linha) in enumerate(problemas.iterrows(), start=1):

    print("\n" + "=" * 90)
    print(f"REGISTRO {i}")
    print("=" * 90)

    for coluna in colunas_exibir:
        print(f"\n{coluna}")
        print(f"→ {linha[coluna]}")

# ============================================================
# VERIFICAR TCLE
# ============================================================

col_tcle = df.columns[1]

print("\n" + "=" * 90)
print("RESPOSTA AO TCLE / CRITÉRIO DE INCLUSÃO")
print("=" * 90)

for i, (_, linha) in enumerate(problemas.iterrows(), start=1):

    print(f"\nRegistro {i}:")
    print(linha[col_tcle])