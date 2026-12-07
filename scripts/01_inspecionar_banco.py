import pandas as pd
from pathlib import Path

# ============================================================
# CAMINHOS
# ============================================================

BASE = Path(__file__).resolve().parent.parent
ARQUIVO = BASE / "dados" / "Informações de contato (respostas).xlsx"

# ============================================================
# LEITURA
# ============================================================

df = pd.read_excel(ARQUIVO)

print("=" * 70)
print("INSPEÇÃO INICIAL DO BANCO")
print("=" * 70)

print(f"\nParticipantes: {df.shape[0]}")
print(f"Variáveis: {df.shape[1]}")

print("\nVARIÁVEIS ENCONTRADAS:")
print("-" * 70)

for numero, coluna in enumerate(df.columns, start=1):
    print(f"{numero:02d}. {coluna}")