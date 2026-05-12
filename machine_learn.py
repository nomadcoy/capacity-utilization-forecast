import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score


# ==========================================
# PASSO 1 - CARREGAR DADOS
# ==========================================
dados = [
    [77.3, 77.8, 77.5, 77.8, 78.4, 77.8, 78.4, 78.4, 78.5, 79.2, 79.3, 79.9],
    [80.1, 80.7, 80.5, 80.5, 80.5, 80.8, 80.4, 80.5, 78.8, 79.7, 80.4, 80.7],
    [80.7, 80.6, 80.7, 80.8, 80.7, 80.8, 80.6, 80.8, 80.4, 80.2, 80.0, 80.6],
    [80.1, 80.7, 80.7, 81.1, 81.0, 80.9, 80.7, 80.8, 80.9, 80.7, 81.1, 81.1],
    [81.1, 80.8, 80.5, 80.0, 79.6, 79.4, 79.0, 77.7, 74.2, 74.9, 73.8, 71.6],
    [69.7, 69.2, 68.1, 67.5, 66.8, 66.5, 67.3, 68.1, 68.8, 69.0, 69.4, 69.9],
    [70.8, 71.2, 71.8, 72.2, 73.3, 73.6, 74.0, 74.4, 74.7, 74.6, 74.7, 75.5],
    [75.4, 75.1, 75.9, 75.6, 75.7, 75.8, 76.1, 76.6, 76.4, 76.8, 76.7, 76.9],
    [77.3, 77.4, 76.8, 77.2, 77.3, 77.1, 77.1, 76.7, 76.5, 76.6, 76.8, 76.8],
    [76.8, 77.0, 77.2, 77.1, 77.0, 77.1, 76.8, 77.2, 77.5, 77.4, 77.5, 77.6],
    [77.3, 77.8, 78.5, 78.5, 78.7, 78.9, 79.0, 78.8, 78.9, 78.9, 79.3, 79.2],
    [78.6, 78.1, 77.8, 77.3, 77.0, 76.8, 77.3, 77.2, 77.0, 76.6, 76.1, 75.7],
    [76.1, 75.7, 75.2, 75.4, 75.2, 75.5, 75.6, 75.4, 75.3, 75.3, 74.9, 75.4],
    [75.2, 74.9, 75.4, 76.2, 76.4, 76.6, 76.5, 76.2, 76.4, 77.4, 77.6, 77.9],
    [77.9, 78.2, 78.6, 79.5, 78.8, 79.4, 79.5, 79.9, 79.9, 79.8, 79.8, 79.7],
    [79.1, 78.6, 78.5, 78.0, 78.0, 77.9, 77.5, 77.9, 77.6, 76.9, 77.3, 77.0],
    [76.5, 76.8, 73.8, 64.1, 65.2, 69.5, 72.2, 73.0, 73.1, 73.9, 74.3, 75.4],
    [75.9, 73.6, 75.8, 76.1, 76.9, 77.3, 77.8, 77.7, 76.9, 78.0, 78.6, 78.4],
    [78.1, 78.6, 79.0, 79.0, 78.9, 78.6, 78.7, 78.5, 78.6, 78.5, 78.2, 77.1],
    [77.6, 77.6, 77.8, 77.9, 77.5, 76.8, 77.4, 77.3, 77.3, 76.9, 77.1, 76.9],
    [75.8, 76.5, 76.6, 76.4, 76.8, 76.8, 76.0, 76.3, 75.7, 75.4, 75.2, 75.9],
    [75.6, 76.3, 76.1, 76.1, 75.9, 76.2, 76.4, 76.1, 76.0, 75.6, 75.4, 75.7]
]

dados = np.array(dados)
serie = dados.flatten()


# ==========================================
# PASSO 2 - CRIAR FEATURES TEMPORAIS
# ==========================================
def criar_janelas(serie, janela=12):
    X = []
    y = []

    for i in range(len(serie) - janela):
        X.append(serie[i:i+janela])
        y.append(serie[i+janela])

    return np.array(X), np.array(y)


X, y = criar_janelas(serie, janela=12)


# ==========================================
# PASSO 3 - DIVIDIR TREINO E TESTE
# ==========================================
divisao = int(len(X) * 0.8)

X_treino = X[:divisao]
X_teste = X[divisao:]

y_treino = y[:divisao]
y_teste = y[divisao:]


# ==========================================
# PASSO 4 - TREINAR MODELO
# ==========================================
modelo_randomforest = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)

modelo_randomforest.fit(X_treino, y_treino)


# ==========================================
# PASSO 5 - AVALIAR MODELO
# ==========================================
previsoes = modelo_randomforest.predict(X_teste)

rmse = np.sqrt(mean_squared_error(y_teste, previsoes))
r2 = r2_score(y_teste, previsoes)

print("RMSE:", rmse)
print("R2:", r2)


# ==========================================
# PASSO 6 - VISUALIZAR RESULTADOS
# ==========================================
plt.figure(figsize=(12, 5))
plt.plot(y_teste, label="Real")
plt.plot(previsoes, label="Previsto")
plt.title("Previsão da capacidade instalada (G17) com Random Forest")
plt.legend()
plt.grid(True)
plt.show()


# ==========================================
# PASSO 7 - PREVER PRÓXIMOS 12 MESES
# ==========================================
ultimos_12_meses = serie[-12:].reshape(1, -1)

proximos_12 = []

janela_atual = ultimos_12_meses.copy()

for i in range(12):
    previsao = modelo_randomforest.predict(janela_atual)[0]
    proximos_12.append(previsao)

    nova_janela = np.append(
        janela_atual[0][1:],
        previsao
    )

    janela_atual = nova_janela.reshape(1, -1)


print("\nPREVISÃO PRÓXIMOS 12 MESES:")
print(proximos_12)


# ==========================================
# PASSO 8 - PLOT FUTURO
# ==========================================
plt.figure(figsize=(12, 5))

plt.plot(serie[-36:], label="Histórico recente")
plt.plot(
    range(36, 48),
    proximos_12,
    label="Previsão futura"
)

plt.title("Forecast - Capacidade instalada (G17) - Random Forest")
plt.legend()
plt.grid(True)
plt.show()