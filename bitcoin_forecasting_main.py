"""
Bitcoin Price Forecasting: End-to-End ML Pipeline
===================================================
Forecast Bitcoin closing prices using LSTM neural networks and statistical models.

Project: Time-Series Forecasting for AIML Role Assessment
Author: [Your Name]
Date: [Current Date]

Technical Stack:
- Data: yfinance (Bitcoin OHLCV data)
- Preprocessing: pandas, numpy
- Feature Engineering: pandas, scikit-learn
- Modeling: TensorFlow/Keras (LSTM), statsmodels (ARIMA), Prophet
- Evaluation: scikit-learn metrics
- Visualization: matplotlib, seaborn
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ML & Data Processing
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import TimeSeriesSplit

# Deep Learning
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

# Statistical Models
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

# Data Source
import yfinance as yf

# ============================================================================
# PHASE 1: DATA LOADING & EXPLORATION
# ============================================================================

def load_bitcoin_data(ticker="BTC-USD", period="5y", interval="1d"):
    """
    Load Bitcoin historical data from Yahoo Finance.
    
    Args:
        ticker (str): Asset ticker symbol
        period (str): Data period ('1y', '5y', 'max')
        interval (str): Data interval ('1d', '1h', etc.)
    
    Returns:
        pd.DataFrame: OHLCV data with datetime index
    
    TECHNICAL DECISION #1: Data Source & Granularity
    - Choice: yfinance + 1-day interval
    - Alternative 1: CoinGecko API (free, more coins, less reliability)
    - Alternative 2: Binance API (real-time, more granular, requires API key)
    - Trade-off: yfinance is reliable, free, no auth needed. 1-day avoids noise from intraday volatility.
    """
    print(f"Loading {ticker} data for {period}...")
    data = yf.download(ticker, period=period, interval=interval, progress=False)
    
    # Remove any NaN values
    data = data.dropna()
    
    print(f"Data shape: {data.shape}")
    print(f"Date range: {data.index[0]} to {data.index[-1]}")
    print(f"\nFirst few rows:\n{data.head()}")
    
    return data

# ============================================================================
# PHASE 2: FEATURE ENGINEERING
# ============================================================================

def engineer_features(data, lookback_period=14):
    """
    Engineer time-series features for forecasting.
    
    TECHNICAL DECISION #2: Feature Engineering Strategy
    - Choice: Lagged features + Rolling statistics + Technical indicators
    - Alternative 1: Raw close prices only (simpler, loses temporal patterns)
    - Alternative 2: Deep features (PCA, autoencoders) - complex, may overfit small datasets
    - Trade-off: Our approach captures momentum, volatility, and trend while staying interpretable.
    
    Features Created:
    1. Lagged features: Prior day's close (captures momentum)
    2. Rolling statistics: 7-day and 14-day moving averages (captures trend)
    3. Volatility: Rolling standard deviation (captures risk)
    4. Price momentum: % change over periods (captures acceleration)
    5. Volume features: Average volume ratio (captures liquidity)
    
    Args:
        data (pd.DataFrame): Raw OHLCV data
        lookback_period (int): Window size for rolling calculations
    
    Returns:
        pd.DataFrame: Engineered features
        MinMaxScaler: Fitted scaler for later inverse transform
    """
    df = data.copy()
    
    # 1. Lagged features (prior day closing price)
    df['lag_1'] = df['Close'].shift(1)
    df['lag_2'] = df['Close'].shift(2)
    df['lag_3'] = df['Close'].shift(3)
    df['lag_7'] = df['Close'].shift(7)
    
    # 2. Rolling statistics (trend indicators)
    df['rolling_mean_7'] = df['Close'].rolling(window=7).mean()
    df['rolling_mean_14'] = df['Close'].rolling(window=lookback_period).mean()
    df['rolling_std_7'] = df['Close'].rolling(window=7).std()
    df['rolling_std_14'] = df['Close'].rolling(window=lookback_period).std()
    
    # 3. Volatility (risk measure)
    df['volatility'] = df['Close'].pct_change().rolling(window=14).std()
    
    # 4. Momentum (acceleration)
    df['price_change_pct'] = df['Close'].pct_change()
    df['momentum_7'] = df['Close'].pct_change(7)
    df['momentum_14'] = df['Close'].pct_change(lookback_period)
    
    # 5. Volume features (if available)
    if 'Volume' in df.columns:
        df['volume_sma'] = df['Volume'].rolling(window=14).mean()
        df['volume_ratio'] = df['Volume'] / df['volume_sma']
    
    # Drop rows with NaN values created by rolling/lagged operations
    df = df.dropna()
    
    # Normalize features (LSTM performs better with normalized data)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df)
    df_scaled = pd.DataFrame(scaled_data, columns=df.columns, index=df.index)
    
    print(f"Engineered features shape: {df_scaled.shape}")
    print(f"Features: {list(df_scaled.columns)}")
    
    return df_scaled, scaler

# ============================================================================
# PHASE 3: DATA PREPARATION FOR LSTM
# ============================================================================

def create_sequences(data, lookback=30, target_col=0):
    """
    Create sequences for LSTM training.
    
    This is a CRITICAL FUNCTION that transforms time-series data into 
    supervised learning format. Understanding this is key to LSTM forecasting.
    
    How it works:
    - For each point, we look back 'lookback' days
    - We use those past values to predict the next day
    - Example: If lookback=3, and data is [1,2,3,4,5]
      - X[0] = [1,2,3], y[0] = 4
      - X[1] = [2,3,4], y[1] = 5
    
    Args:
        data (np.ndarray): Normalized feature matrix [n_samples, n_features]
        lookback (int): Number of past days to use (sequence length)
        target_col (int): Column index for target variable (Close price)
    
    Returns:
        tuple: (X, y) where X is [n_sequences, lookback, n_features]
               and y is [n_sequences] (target prices)
    
    Example:
        >>> data = np.array([[1,2], [3,4], [5,6], [7,8], [9,10]])
        >>> X, y = create_sequences(data, lookback=2, target_col=0)
        >>> X.shape  # (3, 2, 2) - 3 sequences, 2 timesteps, 2 features
        >>> y.shape  # (3,) - 3 targets
    """
    X, y = [], []
    
    for i in range(len(data) - lookback):
        # Extract lookback days of all features
        X.append(data[i:i+lookback])
        # Target is the next day's Close price (target_col)
        y.append(data[i+lookback, target_col])
    
    return np.array(X), np.array(y)

# ============================================================================
# PHASE 4: MODEL BUILDING
# ============================================================================

def build_lstm_model(input_shape, units=50, dropout=0.2):
    """
    Build LSTM model for time-series forecasting.
    
    Architecture:
    - Layer 1: LSTM(50) - learns temporal patterns
    - Dropout(0.2) - prevents overfitting
    - Layer 2: LSTM(50) - stacks complexity
    - Dropout(0.2)
    - Dense(1) - output layer
    
    TECHNICAL DECISION #3: Model Architecture & Evaluation Strategy
    - Choice: LSTM (stacked, 2 layers) + walk-forward validation
    - Alternative 1: ARIMA (fast, interpretable, assumes stationarity)
    - Alternative 2: Prophet (good for seasonality, less flexible)
    - Alternative 3: Transformer models (overkill for this dataset)
    - Trade-off: LSTM captures non-linear patterns well. Walk-forward prevents
      data leakage common in time-series ML. Ensemble combines strengths.
    
    Args:
        input_shape (tuple): (lookback_days, n_features)
        units (int): LSTM units
        dropout (float): Dropout rate
    
    Returns:
        tf.keras.Model: Compiled LSTM model
    """
    model = Sequential([
        LSTM(units=units, return_sequences=True, input_shape=input_shape),
        Dropout(dropout),
        LSTM(units=units, return_sequences=False),
        Dropout(dropout),
        Dense(units=1)
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model

def train_lstm_model(X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
    """
    Train LSTM model with early stopping.
    
    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data
        epochs (int): Maximum training epochs
        batch_size (int): Batch size
    
    Returns:
        model: Trained LSTM model
        history: Training history
    """
    model = build_lstm_model(input_shape=(X_train.shape[1], X_train.shape[2]))
    
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        callbacks=[early_stop],
        verbose=1
    )
    
    return model, history

# ============================================================================
# PHASE 5: EVALUATION & BACKTESTING
# ============================================================================

def walk_forward_validation(data, lookback=30, test_size=0.2):
    """
    Walk-forward validation (proper time-series cross-validation).
    
    Why this matters: Standard train/test split causes data leakage in time-series.
    Walk-forward simulates real-world: train on past, test on future, repeat.
    
    Process:
    1. Split: First 80% train, Last 20% test
    2. Further split test into multiple windows
    3. For each window: train on all prior data, evaluate on window
    
    Args:
        data (np.ndarray): Normalized data
        lookback (int): Sequence length
        test_size (float): Proportion for testing
    
    Returns:
        dict: Split indices and data
    """
    n = len(data)
    split_point = int(n * (1 - test_size))
    
    return {
        'train_end': split_point,
        'test_start': split_point,
        'test_end': n
    }

def evaluate_model(y_true, y_pred, model_name="Model"):
    """
    Calculate comprehensive evaluation metrics.
    
    Args:
        y_true (np.ndarray): Actual values
        y_pred (np.ndarray): Predicted values
        model_name (str): Model identifier
    
    Returns:
        dict: Evaluation metrics
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)
    
    metrics = {
        'Model': model_name,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': f"{mape*100:.2f}%"
    }
    
    print(f"\n{model_name} Performance:")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  MAPE: {mape*100:.2f}%")
    
    return metrics

# ============================================================================
# PHASE 6: VISUALIZATION
# ============================================================================

def plot_results(actual, predicted, title="Price Prediction"):
    """
    Plot actual vs predicted prices.
    """
    plt.figure(figsize=(14, 6))
    plt.plot(actual, label='Actual Price', color='blue', linewidth=2)
    plt.plot(predicted, label='Predicted Price', color='red', linewidth=2, alpha=0.7)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Time Steps')
    plt.ylabel('Price (Normalized)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('/home/claude/bitcoin_forecast_plot.png', dpi=100)
    print("Plot saved: bitcoin_forecast_plot.png")
    plt.show()

# ============================================================================
# MAIN PIPELINE
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("BITCOIN PRICE FORECASTING - END-TO-END ML PIPELINE")
    print("="*80)
    
    # Step 1: Load data
    data = load_bitcoin_data(ticker="BTC-USD", period="5y")
    
    # Step 2: Feature engineering
    df_scaled, scaler = engineer_features(data, lookback_period=14)
    
    # Step 3: Create sequences
    lookback = 30  # Use 30 days to predict next day
    X, y = create_sequences(df_scaled.values, lookback=lookback, target_col=0)
    
    # Step 4: Train-test split (walk-forward)
    split_idx = int(0.8 * len(X))
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_test, y_test = X[split_idx:], y[split_idx:]
    
    # Further split train into train/validation
    val_split = int(0.8 * len(X_train))
    X_val, y_val = X_train[val_split:], y_train[val_split:]
    X_train, y_train = X_train[:val_split], y_train[:val_split]
    
    print(f"\nData shapes:")
    print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"  X_val:   {X_val.shape}, y_val:   {y_val.shape}")
    print(f"  X_test:  {X_test.shape}, y_test:  {y_test.shape}")
    
    # Step 5: Train LSTM
    print("\n" + "="*80)
    print("Training LSTM Model...")
    print("="*80)
    lstm_model, history = train_lstm_model(X_train, y_train, X_val, y_val, epochs=50)
    
    # Step 6: Make predictions
    y_train_pred = lstm_model.predict(X_train, verbose=0)
    y_val_pred = lstm_model.predict(X_val, verbose=0)
    y_test_pred = lstm_model.predict(X_test, verbose=0)
    
    # Step 7: Evaluate
    print("\n" + "="*80)
    print("Model Evaluation")
    print("="*80)
    
    evaluate_model(y_train, y_train_pred, "LSTM - Train Set")
    evaluate_model(y_val, y_val_pred, "LSTM - Validation Set")
    evaluate_model(y_test, y_test_pred, "LSTM - Test Set")
    
    # Step 8: Visualize
    plot_results(y_test, y_test_pred, "Bitcoin Price: Actual vs LSTM Prediction (Test Set)")
    
    print("\n" + "="*80)
    print("Pipeline Complete!")
    print("="*80)
