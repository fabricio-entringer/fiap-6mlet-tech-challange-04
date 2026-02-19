# Tech Challenge Fase 4 - Explicacao Detalhada do Projeto

## REQUISITO 1: Coleta e Pre-processamento dos Dados

### O que o enunciado pede?

> Coletar dados historicos de acoes usando yfinance e preparar esses dados para alimentar uma rede neural.

### O que foi feito?

Arquivo `src/train.py`, funcao `collect_data` (linha 55):

```python
df = yf.download(symbol, start=start_date, end=end_date, progress=False)
```

O `yfinance` conecta no Yahoo Finance e baixa o historico de precos da acao. No nosso caso, estamos usando **PETR4.SA** (Petrobras). Ele retorna um DataFrame com colunas:

| Coluna | Significado |
|--------|------------|
| Open | Preco de abertura do dia |
| High | Preco mais alto do dia |
| Low | Preco mais baixo do dia |
| **Close** | **Preco de fechamento** (esse e nosso alvo!) |
| Volume | Quantidade de acoes negociadas |

### Pre-processamento - por que e necessario?

Redes neurais trabalham melhor com numeros pequenos e na mesma escala. O preco da Petrobras varia de ~R$5 a ~R$40. Precisamos colocar tudo entre 0 e 1. Para isso, usamos o **MinMaxScaler** (linha 167 do `train.py`):

```python
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)
```

**Exemplo pratico:**
- Preco minimo historico: R$ 5,00 → vira **0.0**
- Preco maximo historico: R$ 40,00 → vira **1.0**
- Preco de R$ 22,50 → vira **0.5**

### Criacao de Sequencias - a parte mais importante!

O LSTM precisa de **sequencias** para aprender. E como se voce dissesse: "olha os ultimos 60 dias, me diz qual sera o preco amanha". Isso esta na funcao `create_sequences` (linha 80):

```python
def create_sequences(data, sequence_length):
    X, y = [], []
    for i in range(sequence_length, len(data)):
        X.append(data[i-sequence_length:i, 0])  # 60 dias anteriores
        y.append(data[i, 0])                     # dia seguinte
    return np.array(X), np.array(y)
```

**Visualizando:**
```
Dados: [d1, d2, d3, d4, ..., d60, d61, d62, ...]

Amostra 1:  X = [d1,  d2,  ..., d60]  →  y = d61
Amostra 2:  X = [d2,  d3,  ..., d61]  →  y = d62
Amostra 3:  X = [d3,  d4,  ..., d62]  →  y = d63
```

A janela vai "deslizando" dia a dia. Cada amostra e um pedaco de 60 dias, e o modelo tenta prever o dia seguinte.

### Divisao Treino/Teste

80% dos dados vao para treino, 20% para teste (linha 174):

```python
split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
```

**Por que nao embaralhamos?** Porque e uma serie temporal! A ordem cronologica importa. Treinamos no passado, testamos no futuro.

---

## REQUISITO 2: Desenvolvimento do Modelo LSTM

### O que o enunciado pede?

> Construir, treinar e avaliar um modelo LSTM com metricas como MAE, RMSE e MAPE.

### O que e um LSTM?

LSTM (Long Short-Term Memory) e um tipo de rede neural que tem **memoria**. Diferente de uma rede normal, o LSTM consegue lembrar informacoes de muitos passos atras. Isso e perfeito para series temporais porque o preco de hoje depende do que aconteceu nos dias e semanas anteriores.

### Arquitetura do modelo

Funcao `build_model` (linha 98 do `train.py`):

```python
model = Sequential([
    Input(shape=input_shape),           # Entrada: (60 dias, 1 feature)
    LSTM(units=50, return_sequences=True),  # 1a camada LSTM: 50 neuronios
    Dropout(0.2),                           # "Desliga" 20% dos neuronios (evita overfitting)
    LSTM(units=50, return_sequences=False), # 2a camada LSTM: 50 neuronios
    Dropout(0.2),                           # Mais dropout
    Dense(units=25, activation='relu'),     # Camada densa: 25 neuronios
    Dense(units=1)                          # Saida: 1 valor (preco previsto)
])
```

**Explicando cada camada:**

```
Entrada (60 dias de precos)
        |
+---------------------+
|  LSTM 50 neuronios  |  <- Aprende padroes temporais
|  return_sequences=True  (passa a sequencia completa pra frente)
+---------------------+
        |
+---------------------+
|  Dropout 20%        |  <- Previne overfitting (decorar os dados)
+---------------------+
        |
+---------------------+
|  LSTM 50 neuronios  |  <- Aprende padroes mais abstratos
|  return_sequences=False  (so retorna o ultimo valor)
+---------------------+
        |
+---------------------+
|  Dropout 20%        |
+---------------------+
        |
+---------------------+
|  Dense 25 neuronios |  <- Processa as features aprendidas
|  ativacao: ReLU     |
+---------------------+
        |
+---------------------+
|  Dense 1 neuronio   |  <- Saida: preco previsto
+---------------------+
```

### Treinamento

O treinamento usa duas tecnicas inteligentes (linha 191):

- **EarlyStopping**: se o modelo parar de melhorar por 10 epocas, para de treinar automaticamente (evita desperdicio e overfitting)
- **ModelCheckpoint**: salva automaticamente o melhor modelo encontrado durante o treino

```python
history = model.fit(
    X_train, y_train,
    epochs=100,           # no maximo 100 epocas
    batch_size=32,        # processa 32 amostras por vez
    validation_split=0.1, # 10% do treino vira validacao
    callbacks=[early_stopping, model_checkpoint]
)
```

### Avaliacao - as 3 metricas

Funcao `evaluate_model` (linha 127):

| Metrica | O que mede | Como interpretar |
|---------|-----------|-----------------|
| **MAE** | Erro medio absoluto em R$ | "Em media, o modelo erra R$ X" |
| **RMSE** | Raiz do erro quadratico medio | Penaliza erros grandes mais fortemente |
| **MAPE** | Erro percentual medio | "O modelo erra X% em media" |

```python
mae = mean_absolute_error(y_true, y_pred)           # Ex: R$ 1.50
rmse = np.sqrt(mean_squared_error(y_true, y_pred))   # Ex: R$ 2.10
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100  # Ex: 4.2%
```

**Detalhe importante:** antes de calcular, os valores sao **desnormalizados** (voltam para R$) usando `scaler.inverse_transform`. Senao estariamos medindo erro entre 0 e 1, que nao faz sentido.

---

## REQUISITO 3: Salvamento e Exportacao do Modelo

### O que o enunciado pede?

> Salvar o modelo treinado em formato que possa ser usado para inferencia.

### O que foi feito?

Tres artefatos sao salvos (linha 240 do `train.py`):

```
models/
├── lstm_stock_model.keras   <- O modelo LSTM treinado (pesos + arquitetura)
├── scaler.pkl               <- O MinMaxScaler (precisa para normalizar novos dados)
└── model_params.json        <- Parametros e metricas (symbol, MAE, RMSE, etc.)
```

**Por que salvar o scaler?** Porque quando a API receber dados novos, precisa normaliza-los da mesma forma que foi feito no treino. Se o scaler aprendeu que o minimo e R$ 5 e o maximo e R$ 40, esses mesmos valores devem ser usados na inferencia.

**Por que salvar os parametros?** Para a API saber qual acao foi treinada, qual o tamanho da sequencia (60), e para mostrar as metricas do modelo.

---

## REQUISITO 4: Deploy do Modelo - API RESTful

### O que o enunciado pede?

> API com Flask ou FastAPI que receba dados historicos e retorne previsoes.

### O que foi feito?

Arquivo `src/api.py` - uma API FastAPI completa com estes endpoints:

| Metodo | Endpoint | O que faz |
|--------|----------|-----------|
| GET | `/` | Informacoes basicas da API |
| GET | `/health` | Health check (servico esta no ar?) |
| GET | `/model/info` | Metricas e info do modelo carregado |
| **POST** | **`/predict`** | **Previsao automatica** (baixa dados do Yahoo Finance) |
| **POST** | **`/predict/custom`** | **Previsao com dados fornecidos pelo usuario** |
| GET | `/metrics` | Metricas Prometheus |
| POST | `/model/reload` | Recarrega o modelo sem reiniciar |

### Como funciona o `/predict`?

```
Usuario envia: { "symbol": "PETR4.SA", "days": 5 }
                            |
         API baixa os ultimos 60 dias do Yahoo Finance
                            |
         Normaliza com o scaler salvo
                            |
         Passa pelo modelo LSTM
                            |
         Modelo preve dia 1 -> usa essa previsao como entrada -> preve dia 2 -> ...
                            |
         Desnormaliza (volta para R$)
                            |
Resposta: previsao para cada dia util + metricas do modelo
```

O metodo de previsao multi-dia esta na classe `StockPredictor.predict` (linha 164):

```python
for _ in range(n_days):
    input_seq = current_sequence.reshape(1, seq_length, 1)
    pred = self.model.predict(input_seq, verbose=0)[0, 0]
    predictions.append(pred)
    current_sequence = np.append(current_sequence[1:], pred)  # desliza a janela
```

Cada previsao alimenta a proxima - a janela vai "andando" para frente.

### O `/predict/custom` e para que?

Permite que o usuario envie os precos manualmente (sem depender do Yahoo Finance). Util para testar com dados proprios.

### Docker

O **Dockerfile** empacota a API numa imagem Docker:
```
Python 3.11 -> instala dependencias -> copia codigo + modelo -> roda uvicorn
```

Ou seja: qualquer pessoa pode rodar `docker build` + `docker run` e ter a API funcionando, sem instalar nada alem do Docker.

---

## REQUISITO 5: Escalabilidade e Monitoramento

### O que o enunciado pede?

> Ferramentas de monitoramento para rastrear performance em producao (tempo de resposta, uso de recursos).

### O que foi feito?

Uma stack completa com 3 servicos via `docker-compose.yml`:

```
+-------------+     +--------------+     +-------------+
|  FastAPI     |---->|  Prometheus  |---->|  Grafana     |
|  (porta 8000)|     |  (porta 9090)|     |  (porta 3000)|
|              |     |              |     |              |
|  /metrics ---+     |  Coleta a    |     |  Dashboards  |
|  expoe metricas    |  cada 10s    |     |  visuais     |
+-------------+     +--------------+     +-------------+
```

### Metricas expostas pela API (linhas 45-66 do `api.py`):

| Metrica | Tipo | O que mede |
|---------|------|-----------|
| `predictions_total` | Counter | Quantas previsoes ja foram feitas (sucesso/erro) |
| `prediction_latency_seconds` | Histogram | Quanto tempo cada previsao demora |
| `model_info` | Gauge | Info do modelo (symbol, MAE, RMSE, MAPE) |
| `active_requests` | Gauge | Quantas requisicoes estao sendo processadas agora |

O **Prometheus** coleta essas metricas a cada 10 segundos. O **Grafana** le do Prometheus e mostra graficos bonitos em tempo real.

---

## O Notebook

O arquivo `notebooks/lstm_stock_prediction.ipynb` e basicamente **tudo isso junto num formato didatico** - com graficos, explicacoes em markdown, e visualizacoes. Ele serve como documentacao executavel do processo inteiro. Contem:

- Analise exploratoria (graficos de candlestick, correlacoes, medias moveis)
- Todo o pipeline de treino
- Graficos de avaliacao (real vs previsto, dispersao, erros)

---

## Resumo visual do projeto completo

```
phase4/
├── notebooks/lstm_stock_prediction.ipynb  <- Experimentacao e documentacao
├── src/
│   ├── train.py                           <- Script de treino (CLI)
│   └── api.py                             <- API FastAPI
├── models/                                <- Artefatos do modelo (vazio, precisa treinar!)
├── monitoring/                            <- Configs Prometheus + Grafana
├── Dockerfile                             <- Container da API
├── docker-compose.yml                     <- Stack completa (API + monitoramento)
├── Makefile                               <- Atalhos de comandos
└── requirements.txt                       <- Dependencias Python
```
