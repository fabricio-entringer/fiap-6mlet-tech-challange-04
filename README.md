# Previsao de Precos de Acoes com LSTM - PETR4.SA

**Tech Challenge Fase 4** - Pos-Tech FIAP - Machine Learning Engineering

## Indice

1. [Visao Geral](#visao-geral)
2. [Arquitetura do Projeto](#arquitetura-do-projeto)
3. [Coleta e Pre-processamento dos Dados](#coleta-e-pre-processamento-dos-dados)
4. [Modelo LSTM](#modelo-lstm)
5. [Treinamento e Avaliacao](#treinamento-e-avaliacao)
6. [API REST (FastAPI)](#api-rest-fastapi)
7. [Deploy com Docker](#deploy-com-docker)
8. [Monitoramento (Prometheus + Grafana)](#monitoramento-prometheus--grafana)
9. [Como Executar](#como-executar)
10. [Limitacoes e Trabalhos Futuros](#limitacoes-e-trabalhos-futuros)

---

## Visao Geral

Este projeto implementa um pipeline completo de Machine Learning para **previsao do preco de fechamento** da acao **PETR4.SA (Petrobras)** na B3, utilizando uma rede neural **LSTM (Long Short-Term Memory)**.

O pipeline cobre todas as etapas, desde a coleta de dados ate o deploy em producao com monitoramento:

```
Coleta de Dados -> Pre-processamento -> Treinamento LSTM -> API REST -> Monitoramento
  (yfinance)       (MinMaxScaler)       (TensorFlow)       (FastAPI)   (Prometheus+Grafana)
```

### Stack Tecnologica

| Camada             | Tecnologia                          |
|--------------------|-------------------------------------|
| Linguagem          | Python 3.11                         |
| Deep Learning      | TensorFlow 2.13+ / Keras 3.0+      |
| Dados              | pandas, numpy, yfinance             |
| Pre-processamento  | scikit-learn (MinMaxScaler)         |
| API                | FastAPI + Uvicorn                   |
| Monitoramento      | Prometheus + Grafana                |
| Containerizacao    | Docker + Docker Compose             |

---

## Arquitetura do Projeto

```
fiap-phase4/
├── notebooks/
│   └── lstm_stock_prediction.ipynb   # Analise exploratoria + treinamento interativo
├── src/
│   ├── __init__.py
│   ├── train.py                      # Script de treinamento (CLI)
│   └── api.py                        # API REST (FastAPI)
├── models/                           # Artefatos gerados pelo treinamento
│   ├── lstm_stock_model.keras        # Modelo LSTM treinado
│   ├── best_lstm_model.keras         # Melhor checkpoint (menor val_loss)
│   ├── scaler.pkl                    # MinMaxScaler ajustado aos dados
│   └── model_params.json             # Hiperparametros e metricas
├── monitoring/
│   ├── prometheus.yml                # Configuracao do Prometheus
│   └── grafana/
│       └── provisioning/             # Datasources e dashboards pre-configurados
├── test/
│   └── http/
│       └── predict.http              # Requisicoes de teste para a API
├── Dockerfile                        # Imagem Docker da API
├── docker-compose.yml                # Orquestracao (API + Prometheus + Grafana)
├── Makefile                          # Atalhos de comandos
└── requirements.txt                  # Dependencias Python
```

---

## Coleta e Pre-processamento dos Dados

### Fonte dos Dados

Os dados historicos sao coletados via **Yahoo Finance** (biblioteca `yfinance`), cobrindo o periodo de **janeiro de 2018 ate a data atual** (~8 anos de historico). A acao utilizada e a **PETR4.SA** (Petrobras ON, negociada na B3).

```python
df = yf.download("PETR4.SA", start="2018-01-01", end="2026-02-15", progress=False)
```

O DataFrame resultante contem as colunas: `Open`, `High`, `Low`, `Close` e `Volume`. Para o treinamento, utilizamos apenas a coluna **Close** (preco de fechamento), pois o objetivo e prever esse valor.

### Normalizacao

Redes neurais convergem melhor quando os dados de entrada estao em escalas pequenas e uniformes. Aplicamos o **MinMaxScaler** do scikit-learn para normalizar os precos para o intervalo [0, 1]:

```python
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)
```

O scaler e salvo como artefato (`scaler.pkl`) para ser reutilizado na inferencia, garantindo que dados novos sejam normalizados com os mesmos parametros do treinamento.

### Criacao de Sequencias (Janela Deslizante)

O LSTM recebe sequencias temporais como entrada. Utilizamos uma **janela deslizante de 60 dias**: os 60 precos anteriores sao usados para prever o preco do dia seguinte.

```python
def create_sequences(data, sequence_length=60):
    X, y = [], []
    for i in range(sequence_length, len(data)):
        X.append(data[i-sequence_length:i, 0])  # 60 dias anteriores
        y.append(data[i, 0])                     # dia seguinte (alvo)
    return np.array(X), np.array(y)
```

Exemplo visual:

```
Amostra 1:  X = [d1,  d2,  ..., d60]  ->  y = d61
Amostra 2:  X = [d2,  d3,  ..., d61]  ->  y = d62
Amostra 3:  X = [d3,  d4,  ..., d62]  ->  y = d63
```

### Divisao Treino/Teste

Os dados sao divididos em **80% treino e 20% teste**, respeitando a **ordem cronologica** (sem embaralhamento). Em series temporais, embaralhar os dados causaria vazamento de informacao do futuro para o passado, invalidando a avaliacao.

```python
split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]
```

---

## Modelo LSTM

### Por que LSTM?

O LSTM (Long Short-Term Memory) e uma arquitetura de rede neural recorrente projetada para capturar **dependencias de longo prazo** em sequencias. Diferente de redes feedforward tradicionais, o LSTM possui "celulas de memoria" que decidem quais informacoes reter ou descartar ao longo do tempo. Isso o torna adequado para series temporais financeiras, onde o preco atual pode depender de padroes observados semanas ou meses antes.

### Arquitetura

```
Input (60 timesteps, 1 feature)
         |
   LSTM (50 unidades, return_sequences=True)
         |
   Dropout (20%)
         |
   LSTM (50 unidades, return_sequences=False)
         |
   Dropout (20%)
         |
   Dense (25 neuronios, ativacao ReLU)
         |
   Dense (1 neuronio - saida: preco previsto)
```

```python
model = Sequential([
    Input(shape=(60, 1)),
    LSTM(units=50, return_sequences=True),
    Dropout(0.2),
    LSTM(units=50, return_sequences=False),
    Dropout(0.2),
    Dense(units=25, activation='relu'),
    Dense(units=1)
])
```

**Decisoes de design:**

| Decisao | Justificativa |
|---------|--------------|
| 2 camadas LSTM empilhadas | A primeira camada (`return_sequences=True`) passa a sequencia completa para a segunda, permitindo aprender representacoes hierarquicas dos padroes temporais |
| 50 unidades por camada | Equilibrio entre capacidade de aprendizado e risco de overfitting para o volume de dados disponivel |
| Dropout de 20% | Regularizacao que "desliga" aleatoriamente 20% dos neuronios durante o treino, reduzindo overfitting |
| Camada Dense intermediaria (25) | Transicao gradual entre as features aprendidas pelo LSTM e a saida escalar |
| Saida com 1 neuronio (sem ativacao) | Regressao pura - o valor de saida e o preco previsto diretamente |

---

## Treinamento e Avaliacao

### Hiperparametros

| Parametro | Valor | Justificativa |
|-----------|-------|--------------|
| Otimizador | Adam (lr=0.001) | Otimizador adaptativo com bom desempenho geral, learning rate padrao |
| Loss | Mean Squared Error (MSE) | Padrao para regressao, penaliza erros grandes |
| Batch size | 32 | Equilibrio entre velocidade e estabilidade do gradiente |
| Epocas maximo | 100 | Limite superior; EarlyStopping interrompe antes se necessario |
| Validation split | 10% | 10% do conjunto de treino e reservado para validacao durante o treinamento |

### Callbacks

- **EarlyStopping**: monitora o `val_loss` e para o treinamento se nao houver melhora por 10 epocas consecutivas (`patience=10`). Restaura os pesos da melhor epoca automaticamente (`restore_best_weights=True`).
- **ModelCheckpoint**: salva o modelo com menor `val_loss` como `best_lstm_model.keras`, garantindo que o melhor estado nao seja perdido.

```python
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ModelCheckpoint('models/best_lstm_model.keras', monitor='val_loss', save_best_only=True)
]

history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.1,
    callbacks=callbacks
)
```

No treinamento realizado, o EarlyStopping parou na **epoca 31**, sendo que a melhor epoca foi a **21**.

### Metricas de Avaliacao

As metricas sao calculadas sobre o conjunto de teste (20% dos dados), com valores **desnormalizados** (convertidos de volta para R$):

| Metrica | Valor | Interpretacao |
|---------|-------|---------------|
| **MAE** (Mean Absolute Error) | R$ 0.65 | Em media, o modelo erra R$ 0.65 no preco de fechamento |
| **RMSE** (Root Mean Squared Error) | R$ 0.89 | Penaliza erros maiores mais fortemente que o MAE |
| **MAPE** (Mean Absolute Percentage Error) | 2.09% | O erro medio percentual e de ~2% |

```python
mae  = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
```

### Artefatos Gerados

O treinamento gera 3 artefatos no diretorio `models/`:

| Arquivo | Formato | Conteudo |
|---------|---------|----------|
| `lstm_stock_model.keras` | Keras | Modelo completo (arquitetura + pesos) |
| `scaler.pkl` | joblib/pickle | MinMaxScaler ajustado, necessario para normalizar dados na inferencia |
| `model_params.json` | JSON | Hiperparametros, metricas, symbol, datas de treino |

---

## API REST (FastAPI)

A API serve o modelo treinado para inferencia em tempo real. Ao iniciar, carrega os 3 artefatos do diretorio `models/`.

### Endpoints

| Metodo | Endpoint | Descricao |
|--------|----------|-----------|
| `GET` | `/` | Informacoes basicas da API |
| `GET` | `/health` | Health check (status do servico e do modelo) |
| `GET` | `/model/info` | Metricas e parametros do modelo carregado |
| `POST` | `/predict` | Previsao automatica: baixa os ultimos 60 dias do Yahoo Finance e gera previsoes |
| `POST` | `/predict/custom` | Previsao com precos fornecidos pelo usuario (minimo 60 valores) |
| `GET` | `/metrics` | Metricas no formato Prometheus |
| `POST` | `/model/reload` | Recarrega o modelo sem reiniciar o servico |
| `GET` | `/docs` | Swagger UI (documentacao interativa) |

### Fluxo de Previsao (`/predict`)

```
1. Recebe { "days": 5 }
2. Baixa os ultimos 60 precos de fechamento via Yahoo Finance
3. Normaliza com o scaler salvo
4. Para cada dia solicitado:
   a. Passa a sequencia de 60 dias pelo modelo
   b. Obtem a previsao para o dia seguinte
   c. Adiciona a previsao na sequencia e remove o dia mais antigo (janela deslizante)
5. Desnormaliza as previsoes (volta para R$)
6. Retorna as previsoes com datas uteis e metricas do modelo
```

### Exemplo de Uso

**Requisicao:**

```bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"days": 5}'
```

**Resposta:**

```json
{
  "symbol": "PETR4.SA",
  "last_known_price": 36.42,
  "last_known_date": "2026-02-14",
  "predictions": [
    {"date": "2026-02-17", "predicted_price": 36.55, "day_number": 1},
    {"date": "2026-02-18", "predicted_price": 36.68, "day_number": 2},
    {"date": "2026-02-19", "predicted_price": 36.72, "day_number": 3},
    {"date": "2026-02-20", "predicted_price": 36.80, "day_number": 4},
    {"date": "2026-02-21", "predicted_price": 36.85, "day_number": 5}
  ],
  "model_metrics": {"mae": 0.65, "rmse": 0.89, "mape": 2.09},
  "generated_at": "2026-02-15T10:30:00"
}
```

---

## Deploy com Docker

### Dockerfile

A API e empacotada em uma imagem Docker baseada em `python:3.11-slim`:

- Instala as dependencias do `requirements.txt`
- Copia o codigo-fonte (`src/`) e os artefatos do modelo (`models/`)
- Cria um usuario nao-root (`appuser`) por seguranca
- Expoe a porta 8000 e configura healthcheck nativo

### Docker Compose

O `docker-compose.yml` orquestra **3 servicos** em uma rede interna:

```
+-------------------------+     +-------------------+     +-------------------+
|  stock-prediction-api   |     |    prometheus      |     |      grafana      |
|  (porta 8000)           |     |    (porta 9091)    |     |    (porta 3000)   |
|                         |     |                    |     |                   |
|  FastAPI + Uvicorn      |<----|  Coleta metricas   |<----|  Dashboards       |
|  /metrics endpoint      |     |  a cada 10s        |     |  pre-configurados |
+-------------------------+     +-------------------+     +-------------------+
              |                          |                          |
              +--------------- stock-net (bridge) ----------------+
```

### Como subir a stack completa

```bash
# 1. Build e start de todos os servicos
docker-compose up -d

# 2. Verificar se os containers estao rodando
docker-compose ps

# 3. Verificar logs da API
docker-compose logs -f api
```

### Como parar

```bash
docker-compose down
```

### Acessos apos o deploy

| Servico | URL | Credenciais |
|---------|-----|-------------|
| API (Swagger) | http://localhost:8000/docs | - |
| API (Health) | http://localhost:8000/health | - |
| Prometheus | http://localhost:9091 | - |
| Grafana | http://localhost:3000 | `admin` / `admin123` |

---

## Monitoramento (Prometheus + Grafana)

### Metricas Expostas pela API

A API expoe metricas no formato Prometheus via o endpoint `/metrics`:

| Metrica | Tipo Prometheus | Descricao |
|---------|----------------|-----------|
| `predictions_total` | Counter | Total de previsoes realizadas, por symbol e status (success/error) |
| `prediction_latency_seconds` | Histogram | Distribuicao de latencia das previsoes (buckets: 0.1s a 10s) |
| `model_info` | Gauge | Informacoes do modelo (symbol, MAE, RMSE, MAPE) |
| `active_requests` | Gauge | Numero de requisicoes sendo processadas no momento |

### Prometheus

O Prometheus esta configurado para fazer scraping das metricas da API a cada **10 segundos**:

```yaml
scrape_configs:
  - job_name: 'stock-prediction-api'
    static_configs:
      - targets: ['api:8000']
    metrics_path: /metrics
    scrape_interval: 10s
```

Acesse http://localhost:9091 para consultar metricas via PromQL.

### Grafana

O Grafana vem pre-configurado com:

- **Datasource**: Prometheus (provisionado automaticamente)
- **Dashboard**: painel com metricas da API (provisionado automaticamente)

**Para acessar:**

1. Abra http://localhost:3000
2. Login: `admin` / `admin123`
3. Acesse o dashboard pre-configurado em **Dashboards > Browse**

---

## Como Executar

### Pre-requisitos

- Python 3.11+
- Docker e Docker Compose (para deploy containerizado)

### Opcao 1: Execucao Local

```bash
# 1. Criar e ativar ambiente virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou: venv\Scripts\activate  # Windows

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Treinar o modelo
python src/train.py --symbol PETR4.SA --epochs 100

# 4. Iniciar a API
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000

# 5. Acessar a documentacao interativa
# http://localhost:8000/docs
```

**Parametros do treinamento (opcionais):**

```bash
python src/train.py \
  --symbol PETR4.SA \
  --start-date 2018-01-01 \
  --sequence-length 60 \
  --train-size 0.8 \
  --epochs 100 \
  --batch-size 32 \
  --output-dir models
```

### Opcao 2: Docker (stack completa com monitoramento)

```bash
# Build e start
docker-compose up -d

# Verificar status
docker-compose ps

# Ver logs
docker-compose logs -f api

# Parar tudo
docker-compose down
```

### Opcao 3: Makefile (atalhos)

```bash
make help          # Lista todos os comandos disponiveis
make install       # Instala dependencias
make train         # Treina o modelo
make api           # Inicia API local
make docker-up     # Sobe stack Docker completa
make docker-down   # Para todos os servicos
```

### Notebook Interativo

O notebook `notebooks/lstm_stock_prediction.ipynb` contem todo o pipeline de forma interativa e visual, incluindo:

- Analise exploratoria dos dados (graficos de candlestick, correlacoes, medias moveis)
- Pipeline completo de treinamento com visualizacoes
- Graficos de avaliacao (real vs previsto, dispersao, distribuicao de erros)

```bash
jupyter notebook notebooks/lstm_stock_prediction.ipynb
```

---

## Limitacoes e Trabalhos Futuros

### Limitacoes

- **Fator unico**: o modelo utiliza apenas o preco de fechamento historico, sem considerar fatores externos como noticias, indicadores macroeconomicos ou sentimento de mercado
- **Acumulo de erro em previsoes multi-dia**: cada previsao alimenta a proxima, propagando e amplificando erros ao longo dos dias
- **Modelo univariado**: utiliza apenas a coluna `Close`; a inclusao de `Volume`, `Open`, `High` e `Low` como features adicionais poderia melhorar o desempenho

### Trabalhos Futuros

- Incorporar features exogenas (volume, indicadores tecnicos como RSI, MACD, medias moveis)
- Testar arquiteturas alternativas (GRU, Transformer, modelos hibridos CNN-LSTM)
- Implementar retreinamento automatico periodico
- Adicionar alertas no Grafana para degradacao de performance

### Aviso

Este projeto tem **fins exclusivamente educacionais**. As previsoes geradas nao constituem recomendacao de investimento.
