# Hälsostudie – Statistisk analys i Python

## Syfte

Syftet med projektet är att analysera hälsodata med hjälp av
statistiska metoder, sannolikhetslära och linjär algebra.

Projektet är uppdelat i två delar.

## Del 1 – Statistisk analys

- Beskrivande statistik
- Visualisering av hälsodata
- Sannolikhetsberäkningar och simulering
- Konfidensintervall
- Bootstrap
- Hypotesprövning med Welchs t-test
- Power-analys

## Del 2 – Fördjupning och pipeline

I del 2 vidareutvecklas projektet genom att strukturera
koden i funktioner, moduler och en klass.

Följande analyser har även lagts till:

- Korrelationsanalys
- Enkel linjär regression
- Multipel linjär regression
- Utvärdering på tränings- och testdata
- Jämförelse av regressionsmodeller

Regressionskoefficienterna beräknas med minsta
kvadratmetoden med hjälp av NumPy.

## Projektstruktur

```
Inlamning-health-study/
├── data/
│   └── health_study_dataset.csv
├── notebooks/
│   ├── report.ipynb
│   └── report del2.ipynb
├── src/
│   ├── statistics_utils.py
│   └── health_analyzer.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

Installera projektets beroenden genom att köra:

```bash
python -m pip install -r requirements.txt
```

## Användning

Öppna `notebooks/report del2.ipynb` i Jupyter Notebook
eller Visual Studio Code och kör samtliga kodceller
i ordning.

## Bibliotek

- Pandas
- NumPy
- Matplotlib
- SciPy
- Scikit-learn
- Jupyter Notebook

## Resultat

Ålder uppvisade det starkaste linjära sambandet med
systoliskt blodtryck.

Vid jämförelse av regressionsmodeller på testdata
presterade modellen med ålder, kolesterol och vikt bäst,
med en förklaringsgrad på 42,2 %.