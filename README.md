# Academic stress and self-reported stimulant medication exposure among health sciences students: a cross-sectional study

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24928685.svg)](https://doi.org/10.5281/zenodo.24928685)

Analysis code, aggregated results, data dictionary and figures for the study above (manuscript in preparation).
*Código de análise, resultados agregados, dicionário de variáveis e figuras do estudo (manuscrito em preparação).*

## Study at a glance

| | |
|---|---|
| Design | Cross-sectional, anonymous online questionnaire (Google Forms) |
| Population | Undergraduate health sciences students (medicine, dentistry, physiotherapy, biomedicine, nursing) |
| Sample | 173 respondents; 171 with evaluable outcome data |
| Exposure | Perceived course-related academic stress (ordinal: low, moderate, high, very high) |
| Outcome | Self-reported history of stimulant medication exposure (methylphenidate, lisdexamfetamine), defined from the medication-use screening item plus pharmacological classification of the reported medication names |
| Main model | Logistic regression adjusted for severe sleep restriction (< 4 h/night during exam periods); adjusted marginal probabilities by stress category |
| Main result | Adjusted OR per one-category increase in stress = 1.67 (95% CI 1.06–2.64; p = 0.027) |

## Repository contents

```
scripts/   Python analysis pipeline (run in numerical order)
tabelas/   Aggregated result tables (xlsx/csv) produced by the scripts
figuras/   Figures (PNG and PDF; EN versions: Figure_1_*_EN, Figure_2_*_EN)
dados/     dicionario_variaveis.csv – data dictionary (no participant data)
```

Key scripts:

| Script | Purpose |
|---|---|
| `09`–`12` | Cleaning of course/period variables and covariate grouping |
| `13`–`17` | Adjusted models, sensitivity analyses, adjusted probabilities with 95% CI |
| `21_construir_variaveis_analiticas.py` | Builds the analytic dataset (pharmacological classes, derived variables) → `dados/banco_analitico_expandido.xlsx` |
| `22`–`26` | Pharmacological profile, exam-related use, factors associated with stimulant exposure, model validation and final results |
| `18_*`, `46_figuras_ingles.py` | Publication figures |

## Data availability

The individual-level questionnaire data are **not** in this repository. Participants were told that results would be reported only in aggregate form, and the dataset contains sensitive health information (psychotropic medication and substance use, mental health). A de-identified version (timestamp, consent text and free-text comments removed) is deposited on Zenodo under **restricted access** and is available to researchers on reasonable request, subject to approval by the authors and a data-use agreement.

To reproduce the analyses after access is granted, place the two files in `dados/`:

- `dados/Informações de contato (respostas).xlsx` (questionnaire export)
- `dados/banco_analitico_expandido.xlsx` (analytic dataset; can also be regenerated with script 21)

## Reproducing

```bash
pip install -r requirements.txt
cd scripts
python 21_construir_variaveis_analiticas.py
python 26_resultados_finais_estimulantes.py
```

Tested with Python 3.12, pandas 3.0, statsmodels 0.15, scipy 1.18, matplotlib 3.11, numpy 2.4, patsy 1.0.

## Ethics

The study followed the ethical principles for research involving human participants. Participation was voluntary and anonymous, with electronic informed consent; no direct identifiers (name, e-mail, registration number) were collected. Research Ethics Committee: Faculdade União Araruama de Ensino Ltda (UNILAGOS), CAAE 98030126.9.0000.0369.

## Authors

Nauber Lopes de Castro; Evelyn Ferreira dos Santos; Lohana da Costa Lima; Alexandre Silva de Almeida; Carlos Eduardo Cardoso; Sonia da Silva Paiva; Luciano Carvalho Rapagnã — Faculdade União Araruama de Ensino (UNILAGOS), Bachelor of Medicine program, Araruama, RJ, Brazil.

## How to cite

Code and aggregated results: https://doi.org/10.5281/zenodo.24928685 (see also `CITATION.cff`).

## License

Code: MIT (`LICENSE`). Tables, figures and documentation: CC BY 4.0.
