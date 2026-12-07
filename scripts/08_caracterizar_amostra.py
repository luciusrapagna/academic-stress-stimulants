import pandas as pd
from pathlib import Path

# ============================================================
# CAMINHOS
# ============================================================

BASE = Path(__file__).resolve().parent.parent
ARQUIVO = BASE / "dados" / "Informações de contato (respostas).xlsx"

df = pd.read_excel(ARQUIVO)

# ============================================================
# VARIÁVEL DE DESFECHO
# ============================================================

col_uso = "10. Você já fez uso de medicamentos calmantes ou estimulantes?"

# Manter os mesmos 171 participantes da análise principal
dados = df[df[col_uso].notna()].copy()

print("=" * 80)
print("CARACTERIZAÇÃO DA AMOSTRA ANALÍTICA")
print("=" * 80)

print(f"\nN = {len(dados)}")

# ============================================================
# VARIÁVEIS DE INTERESSE
# ============================================================

variaveis = {
    "Faixa etária": "1. Faixa etária",
    "Gênero": "2. Gênero",
    "Estado civil": "3. Estado civil",
    "Filhos": "4. Possui filhos?",
    "Trabalho": "6. Você trabalha para custear seus estudos?",
    "Curso": "7. Qual é o seu curso de graduação?",
    "Período": "8. Em qual período do curso você está atualmente?",
    "Formação anterior": "9. Você possui alguma formação acadêmica anterior?"
}

# ============================================================
# FREQUÊNCIAS
# ============================================================

for nome, coluna in variaveis.items():

    print("\n" + "=" * 80)
    print(nome.upper())
    print("=" * 80)

    frequencia = dados[coluna].value_counts(dropna=False)
    percentual = dados[coluna].value_counts(
        normalize=True,
        dropna=False
    ) * 100

    tabela = pd.DataFrame({
        "n": frequencia,
        "%": percentual.round(1)
    })

    print(tabela.to_string())

# ============================================================
# VALORES AUSENTES
# ============================================================

print("\n" + "=" * 80)
print("DADOS AUSENTES")
print("=" * 80)

for nome, coluna in variaveis.items():

    n_missing = dados[coluna].isna().sum()
    pct_missing = n_missing / len(dados) * 100

    print(
        f"{nome:20s}: "
        f"{n_missing:3d} ausentes "
        f"({pct_missing:.1f}%)"
    )