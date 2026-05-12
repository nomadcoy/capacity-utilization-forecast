# Capacity Utilization Forecast with Machine Learning

Projeto em Python para análise e previsão da série temporal de Capacity Utilization dos EUA utilizando Random Forest.

## Objetivo

Explorar forecasting econômico com machine learning aplicado a séries temporais.

O projeto:
- carrega série histórica mensal de capacity utilization;
- transforma dados em janelas temporais de 12 meses;
- treina modelo Random Forest Regressor;
- avalia desempenho com RMSE e R²;
- projeta próximos 12 meses.

## Stack

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Como rodar

```bash
pip install -r requirements.txt
python machine_learn.py
```

## Observações

Este projeto tem finalidade educacional e exploratória, conectando análise econômica, séries temporais e machine learning.