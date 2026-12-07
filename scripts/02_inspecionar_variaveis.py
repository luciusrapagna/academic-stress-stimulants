import pandas as pd
from pathlib import Path

# ============================================================
# CAMINHOS
# ============================================================

BASE = Path(__file__).resolve().parent.parent
ARQUIVO = BASE / "dados" / "Informações de contato (respostas).xlsx"

# ============================================================
# LEITURA DO BANCO
# ============================================================

df = pd.read_excel(ARQUIVO)

# ============================================================
# IDENTIFICAÇÃO DAS VARIÁVEIS
# ============================================================

col_uso = "10. Você já fez uso de medicamentos calmantes ou estimulantes?"

col_estresse = (
    "19. Como você classificaria seu nível de estresse relacionado ao curso?"
)

# ============================================================
# USO DE MEDICAMENTOS
# ============================================================

print("\n" + "=" * 70)
print("USO DE MEDICAMENTOS")
print("=" * 70)

print("\nFrequências absolutas:")
print(df[col_uso].value_counts(dropna=False))

print("\nPercentuais:")
print(
    df[col_uso]
    .value_counts(normalize=True, dropna=False)
    .mul(100)
    .round(2)
)

# ============================================================
# ESTRESSE ACADÊMICO
# ============================================================

print("\n" + "=" * 70)
print("ESTRESSE ACADÊMICO")
print("=" * 70)

print("\nFrequências absolutas:")
print(df[col_estresse].value_counts(dropna=False))

print("\nPercentuais:")
print(
    df[col_estresse]
    .value_counts(normalize=True, dropna=False)
    .mul(100)
    .round(2)
)

# ============================================================
# DADOS COMPLETOS PARA AS DUAS VARIÁVEIS
# ============================================================

n_total = len(df)

n_completos = df[[col_uso, col_estresse]].dropna().shape[0]

print("\n" + "=" * 70)
print("COMPLETUDE DOS DADOS")
print("=" * 70)

print(f"Total de participantes: {n_total}")
print(f"Casos completos para as duas variáveis: {n_completos}")
print(f"Casos excluídos por ausência de informação: {n_total - n_completos}")