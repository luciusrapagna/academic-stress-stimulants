import pandas as pd
import numpy as np
import unicodedata
from pathlib import Path

# ============================================================
# CAMINHOS
# ============================================================

BASE = Path(__file__).resolve().parent.parent
ARQUIVO = BASE / "dados" / "Informações de contato (respostas).xlsx"

df = pd.read_excel(ARQUIVO)

col_uso = "10. Você já fez uso de medicamentos calmantes ou estimulantes?"
col_curso = "7. Qual é o seu curso de graduação?"
col_formacao = "9. Você possui alguma formação acadêmica anterior?"

# Mesmos 171 participantes
dados = df[df[col_uso].notna()].copy()

# ============================================================
# FUNÇÃO PARA NORMALIZAR TEXTO
# ============================================================

def normalizar_texto(valor):

    if pd.isna(valor):
        return ""

    texto = str(valor).strip().lower()

    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(
        c for c in texto
        if not unicodedata.combining(c)
    )

    return texto

# ============================================================
# LIMPEZA DO CURSO
# ============================================================

def limpar_curso(valor):

    texto = normalizar_texto(valor)

    if "medicina" in texto:
        return "Medicina"

    elif "odont" in texto:
        return "Odontologia"

    elif "fisioterapia" in texto:
        return "Fisioterapia"

    elif "biomedicina" in texto:
        return "Biomedicina"

    elif "enfermagem" in texto:
        return "Enfermagem"

    else:
        return "Inconsistente/Outro"


dados["curso_limpo"] = dados[col_curso].apply(limpar_curso)

# ============================================================
# FORMAÇÃO ANTERIOR
# ============================================================

def limpar_formacao(valor):

    texto = normalizar_texto(valor)

    # respostas negativas
    negativos = [
        "nao",
        "n",
        "ensino medio",
        "curso tecnico somente",
        "nao concluida",
        "nao, mas ja fiz",
        "nao. so tecnica"
    ]

    if texto in negativos:
        return "Não"

    if texto.startswith("nao"):
        return "Não"

    # todas as demais respostas indicam alguma formação anterior
    return "Sim"


dados["formacao_anterior_limpa"] = (
    dados[col_formacao].apply(limpar_formacao)
)

# ============================================================
# RESULTADOS
# ============================================================

print("\n" + "=" * 70)
print("CURSO APÓS PADRONIZAÇÃO")
print("=" * 70)

curso = dados["curso_limpo"].value_counts()

curso_pct = (
    dados["curso_limpo"]
    .value_counts(normalize=True)
    .mul(100)
)

resultado_curso = pd.DataFrame({
    "n": curso,
    "%": curso_pct.round(1)
})

print(resultado_curso)

print("\n" + "=" * 70)
print("FORMAÇÃO ANTERIOR APÓS PADRONIZAÇÃO")
print("=" * 70)

formacao = dados["formacao_anterior_limpa"].value_counts()

formacao_pct = (
    dados["formacao_anterior_limpa"]
    .value_counts(normalize=True)
    .mul(100)
)

resultado_formacao = pd.DataFrame({
    "n": formacao,
    "%": formacao_pct.round(1)
})

print(resultado_formacao)

# ============================================================
# MOSTRAR RESPOSTAS DE CURSO PROBLEMÁTICAS
# ============================================================

print("\n" + "=" * 70)
print("RESPOSTAS DE CURSO NÃO CLASSIFICADAS")
print("=" * 70)

problemas = dados[
    dados["curso_limpo"] == "Inconsistente/Outro"
][col_curso]

print(problemas.to_string(index=False))