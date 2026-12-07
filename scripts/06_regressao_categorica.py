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

col_estresse = (
    "19. Como você classificaria seu nível de estresse relacionado ao curso?"
)

dados = df[[col_uso, col_estresse]].dropna().copy()

dados["uso_binario"] = dados[col_uso].map({
    "Não (vá para a pergunta 19)": 0,
    "Sim": 1
})

dados["estresse"] = dados[col_estresse]

# ============================================================
# REGRESSÃO LOGÍSTICA CATEGÓRICA
# Referência = Baixo
# ============================================================

modelo = smf.logit(
    'uso_binario ~ C(estresse, Treatment(reference="Baixo"))',
    data=dados
).fit(disp=False)

print("\n" + "=" * 70)
print("REGRESSÃO LOGÍSTICA — ESTRESSE COMO VARIÁVEL CATEGÓRICA")
print("=" * 70)

print(modelo.summary())

# ============================================================
# ODDS RATIOS E IC95%
# ============================================================

params = modelo.params
conf = modelo.conf_int()

resultado = pd.DataFrame({
    "Beta": params,
    "OR": np.exp(params),
    "IC95_inf": np.exp(conf[0]),
    "IC95_sup": np.exp(conf[1]),
    "p": modelo.pvalues
})

print("\n" + "=" * 70)
print("ODDS RATIOS")
print("Categoria de referência: ESTRESSE BAIXO")
print("=" * 70)

print(resultado.round(4))

# ============================================================
# PROPORÇÕES OBSERVADAS
# ============================================================

print("\n" + "=" * 70)
print("PROPORÇÃO DE USO OBSERVADA")
print("=" * 70)

ordem = ["Baixo", "Moderado", "Alto", "Muito alto"]

for nivel in ordem:

    grupo = dados[dados["estresse"] == nivel]

    n = len(grupo)
    uso = grupo["uso_binario"].sum()
    pct = uso / n * 100

    print(
        f"{nivel:12s}: "
        f"{int(uso):2d}/{n:2d} = {pct:.1f}%"
    )