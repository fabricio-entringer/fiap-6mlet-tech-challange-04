import os
import json
import time
from datetime import datetime, timedelta
from typing import Optional
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
import yfinance as yf
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
import tensorflow as tf

MODEL_PATH = os.getenv('MODEL_PATH', 'models/lstm_stock_model.keras')
SCALER_PATH = os.getenv('SCALER_PATH', 'models/scaler.pkl')
PARAMS_PATH = os.getenv('PARAMS_PATH', 'models/model_params.json')

# prometheus
PREDICTION_COUNTER = Counter('predictions_total', 'Total de previsões realizadas', ['symbol', 'status'])
PREDICTION_LATENCY = Histogram('prediction_latency_seconds', 'Latência das previsões',
                               buckets=[0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 10.0])
MODEL_INFO_GAUGE = Gauge('model_info', 'Informações do modelo', ['symbol', 'mae', 'rmse', 'mape'])
ACTIVE_REQUESTS = Gauge('active_requests', 'Requisições ativas')


# schemas
class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    timestamp: str

class ModelInfoResponse(BaseModel):
    symbol: str
    sequence_length: int
    mae: float
    rmse: float
    mape: float
    training_date: str

class PredictionRequest(BaseModel):
    symbol: Optional[str] = None
    days: int = Field(5, ge=1, le=30)

class PredictionItem(BaseModel):
    date: str
    predicted_price: float
    day_number: int

class PredictionResponse(BaseModel):
    symbol: str
    last_known_price: float
    last_known_date: str
    predictions: list[PredictionItem]
    model_metrics: dict
    generated_at: str

class HistoricalPredictionRequest(BaseModel):
    prices: list[float] = Field(..., min_length=60)
    days: int = Field(5, ge=1, le=30)


class StockPredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.params = None
        self.is_loaded = False

    def load(self, model_path, scaler_path, params_path):
        self.model = tf.keras.models.load_model(model_path)
        self.scaler = joblib.load(scaler_path)
        with open(params_path, 'r') as f:
            self.params = json.load(f)
        self.is_loaded = True

        MODEL_INFO_GAUGE.labels(
            symbol=self.params.get('symbol', 'unknown'),
            mae=str(self.params.get('mae', 0)),
            rmse=str(self.params.get('rmse', 0)),
            mape=str(self.params.get('mape', 0))
        ).set(1)

    def predict(self, sequence, n_days):
        if not self.is_loaded:
            raise ValueError("Modelo não carregado")

        predictions = []
        current_sequence = sequence.copy()
        seq_length = self.params['sequence_length']

        for _ in range(n_days):
            input_seq = current_sequence.reshape(1, seq_length, 1)
            pred = self.model.predict(input_seq, verbose=0)[0, 0]
            predictions.append(pred)
            current_sequence = np.append(current_sequence[1:], pred)

        predictions = np.array(predictions).reshape(-1, 1)
        return self.scaler.inverse_transform(predictions).flatten()

    def get_latest_data(self, symbol):
        seq_length = self.params['sequence_length']
        end_date = datetime.now()
        start_date = end_date - timedelta(days=seq_length * 3)

        df = yf.download(symbol, start=start_date.strftime('%Y-%m-%d'),
                         end=end_date.strftime('%Y-%m-%d'), progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        if len(df) < seq_length:
            raise ValueError(f"Dados insuficientes: {len(df)} < {seq_length}")

        prices = df['Close'].values[-seq_length:]
        last_price = float(df['Close'].iloc[-1])
        last_date = df.index[-1].strftime('%Y-%m-%d')
        prices_scaled = self.scaler.transform(prices.reshape(-1, 1)).flatten()

        return prices_scaled, last_price, last_date


predictor = StockPredictor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        predictor.load(MODEL_PATH, SCALER_PATH, PARAMS_PATH)
        print("Modelo carregado")
    except Exception as e:
        print(f"Modelo não carregado: {e}")
    yield


app = FastAPI(
    title="Stock Price Prediction API",
    description="API para previsão de preços de ações utilizando LSTM",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "name": "Stock Price Prediction API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy" if predictor.is_loaded else "degraded",
        model_loaded=predictor.is_loaded,
        timestamp=datetime.now().isoformat()
    )


@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info():
    if not predictor.is_loaded:
        raise HTTPException(status_code=503, detail="Modelo não carregado")

    return ModelInfoResponse(
        symbol=predictor.params.get('symbol', 'unknown'),
        sequence_length=predictor.params.get('sequence_length', 60),
        mae=predictor.params.get('mae', 0),
        rmse=predictor.params.get('rmse', 0),
        mape=predictor.params.get('mape', 0),
        training_date=predictor.params.get('training_date', 'unknown')
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    if not predictor.is_loaded:
        raise HTTPException(status_code=503, detail="Modelo não carregado")

    ACTIVE_REQUESTS.inc()
    start_time = time.time()
    symbol = request.symbol or predictor.params.get('symbol', 'PETR4.SA')

    try:
        sequence, last_price, last_date = predictor.get_latest_data(symbol)
        predictions = predictor.predict(sequence, request.days)

        last_dt = datetime.strptime(last_date, '%Y-%m-%d')
        future_dates = pd.date_range(start=last_dt + timedelta(days=1),
                                     periods=request.days, freq='B')

        prediction_items = [
            PredictionItem(
                date=date.strftime('%Y-%m-%d'),
                predicted_price=round(float(price), 2),
                day_number=i + 1
            )
            for i, (date, price) in enumerate(zip(future_dates, predictions))
        ]

        PREDICTION_COUNTER.labels(symbol=symbol, status='success').inc()
        PREDICTION_LATENCY.observe(time.time() - start_time)

        return PredictionResponse(
            symbol=symbol,
            last_known_price=round(last_price, 2),
            last_known_date=last_date,
            predictions=prediction_items,
            model_metrics={
                'mae': predictor.params.get('mae', 0),
                'rmse': predictor.params.get('rmse', 0),
                'mape': predictor.params.get('mape', 0)
            },
            generated_at=datetime.now().isoformat()
        )
    except Exception as e:
        PREDICTION_COUNTER.labels(symbol=symbol, status='error').inc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        ACTIVE_REQUESTS.dec()


@app.post("/predict/custom", response_model=PredictionResponse)
async def predict_custom(request: HistoricalPredictionRequest):
    if not predictor.is_loaded:
        raise HTTPException(status_code=503, detail="Modelo não carregado")

    ACTIVE_REQUESTS.inc()
    start_time = time.time()

    try:
        seq_length = predictor.params['sequence_length']
        if len(request.prices) < seq_length:
            raise HTTPException(status_code=400,
                                detail=f"Mínimo {seq_length} preços necessários")

        prices = np.array(request.prices[-seq_length:]).reshape(-1, 1)
        prices_scaled = predictor.scaler.transform(prices).flatten()
        predictions = predictor.predict(prices_scaled, request.days)

        today = datetime.now()
        future_dates = pd.date_range(start=today + timedelta(days=1),
                                     periods=request.days, freq='B')

        prediction_items = [
            PredictionItem(
                date=date.strftime('%Y-%m-%d'),
                predicted_price=round(float(price), 2),
                day_number=i + 1
            )
            for i, (date, price) in enumerate(zip(future_dates, predictions))
        ]

        PREDICTION_COUNTER.labels(symbol='custom', status='success').inc()
        PREDICTION_LATENCY.observe(time.time() - start_time)

        return PredictionResponse(
            symbol='custom',
            last_known_price=round(request.prices[-1], 2),
            last_known_date=today.strftime('%Y-%m-%d'),
            predictions=prediction_items,
            model_metrics={
                'mae': predictor.params.get('mae', 0),
                'rmse': predictor.params.get('rmse', 0),
                'mape': predictor.params.get('mape', 0)
            },
            generated_at=datetime.now().isoformat()
        )
    except HTTPException:
        raise
    except Exception as e:
        PREDICTION_COUNTER.labels(symbol='custom', status='error').inc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        ACTIVE_REQUESTS.dec()


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/model/reload")
async def reload_model():
    try:
        predictor.load(MODEL_PATH, SCALER_PATH, PARAMS_PATH)
        return {"status": "ok", "message": "Modelo recarregado"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
