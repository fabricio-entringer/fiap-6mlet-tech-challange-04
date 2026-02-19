import os
import json
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam


def parse_args():
    parser = argparse.ArgumentParser(description='Treinar modelo LSTM para previsão de ações')
    parser.add_argument('--symbol', type=str, default='PETR4.SA')
    parser.add_argument('--start-date', type=str, default='1900-01-01')
    parser.add_argument('--end-date', type=str, default=None)
    parser.add_argument('--sequence-length', type=int, default=60)
    parser.add_argument('--train-size', type=float, default=0.8)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--output-dir', type=str, default='models')
    return parser.parse_args()


def collect_data(symbol, start_date, end_date=None):
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')

    print(f"Coletando dados de {symbol} ({start_date} até {end_date})...")
    df = yf.download(symbol, start=start_date, end=end_date, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    print(f"Total de registros: {len(df)}")
    return df


def create_sequences(data, sequence_length):
    X, y = [], []
    for i in range(sequence_length, len(data)):
        X.append(data[i-sequence_length:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)


def build_model(input_shape):
    model = Sequential([
        Input(shape=input_shape),
        LSTM(units=50, return_sequences=True),
        Dropout(0.2),
        LSTM(units=50, return_sequences=False),
        Dropout(0.2),
        Dense(units=25, activation='relu'),
        Dense(units=1)
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mean_squared_error',
        metrics=['mae']
    )
    return model


def evaluate_model(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {'mae': float(mae), 'rmse': float(rmse), 'mape': float(mape)}


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # coleta
    df = collect_data(args.symbol, args.start_date, args.end_date)

    # pre-processamento
    data = df[['Close']].values
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    X, y = create_sequences(scaled_data, args.sequence_length)

    split_idx = int(len(X) * args.train_size)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    print(f"Treino: {X_train.shape[0]} amostras | Teste: {X_test.shape[0]} amostras")

    # modelo
    model = build_model((args.sequence_length, 1))
    model.summary()

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
        ModelCheckpoint(
            os.path.join(args.output_dir, 'best_lstm_model.keras'),
            monitor='val_loss', save_best_only=True, verbose=1
        )
    ]

    # treino
    print("\nIniciando treinamento...")
    history = model.fit(
        X_train, y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1
    )

    # avaliação
    y_pred_scaled = model.predict(X_test, verbose=0)
    y_test_original = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_pred_original = scaler.inverse_transform(y_pred_scaled).flatten()

    metrics = evaluate_model(y_test_original, y_pred_original)
    print(f"\nMAE:  R$ {metrics['mae']:.2f}")
    print(f"RMSE: R$ {metrics['rmse']:.2f}")
    print(f"MAPE: {metrics['mape']:.2f}%")

    # salvamento
    model_path = os.path.join(args.output_dir, 'lstm_stock_model.keras')
    model.save(model_path)

    scaler_path = os.path.join(args.output_dir, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)

    params = {
        'symbol': args.symbol,
        'sequence_length': args.sequence_length,
        'train_size': args.train_size,
        'start_date': args.start_date,
        'end_date': args.end_date or datetime.now().strftime('%Y-%m-%d'),
        'epochs_trained': len(history.history['loss']),
        'final_loss': float(history.history['loss'][-1]),
        'final_val_loss': float(history.history['val_loss'][-1]),
        **metrics,
        'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

    params_path = os.path.join(args.output_dir, 'model_params.json')
    with open(params_path, 'w') as f:
        json.dump(params, f, indent=4)

    print(f"\nArtefatos salvos em {args.output_dir}/")
    return metrics


if __name__ == '__main__':
    main()
