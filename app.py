
import os
import io
import base64
import json
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, redirect, url_for, send_file, make_response, Response
import csv  # Not explicitly used, but kept as it was in original
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import tensorflow as tf
from fpdf import FPDF
import xlsxwriter
import yfinance as yf
from pandas_datareader import data as pdr

# Configure environment and settings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
matplotlib.use('Agg')
# Note: some plots override with 'dark_background'
plt.style.use('fivethirtyeight')


# Initialize Flask app
app = Flask(__name__)

# Constants
MODEL_PATH = 'model.keras'
# Make sure this file exists in the same directory or provide the correct path
DATA_PATH = 'BBRI.JK.NEW.csv'
SEQUENCE_LENGTH = 100
STEP = 5  # Used in train_model and calculate_mape
BATCH_SIZE = 64  # Used in train_model, will be passed to template
# Defined but not directly enforced in predict route logic for 'days'
MAX_PREDICTION_DAYS = 30
# Default for training, 'train-split' from form overrides for MAPE calculation
TRAIN_SPLIT_RATIO = 0.9
VALIDATION_SPLIT_RATIO = 0.1  # Used in train_model
EPOCHS = 50  # Used in train_model, will be passed to template
LEARNING_RATE = 0.001  # Used in build_model

# Global variables for storing prediction results to be used by download/export
future_dates = None
predicted_prices = None
prediction_data = None
STOCK_TICKER = "BBRI.JK"


def build_model():
    """Build LSTM model architecture"""
    try:
        # Set seeds for reproducibility
        np.random.seed(42)
        tf.random.set_seed(42)

        model = Sequential([
            LSTM(256, return_sequences=True, input_shape=(SEQUENCE_LENGTH, 1)),
            Dropout(0.2),
            LSTM(128),
            Dropout(0.2),
            Dense(1)
        ])

        optimizer = Adam(learning_rate=LEARNING_RATE)
        model.compile(optimizer=optimizer, loss='mean_squared_error')

        return model
    except Exception as e:
        print(f"Error building model: {str(e)}")
        raise


def load_stock_data():
    """Load and preprocess stock data"""
    try:
        if not os.path.exists(DATA_PATH):
            raise FileNotFoundError(
                f"Data file not found: {DATA_PATH}. Please ensure the CSV file is in the correct location.")

        stock_data = pd.read_csv(DATA_PATH)
        if stock_data.empty:
            raise ValueError("Empty dataset")

        # Convert date and set index
        stock_data['Date'] = pd.to_datetime(stock_data['Date'])
        stock_data.set_index('Date', inplace=True)

        # Validate data quality
        validate_data_quality(stock_data)

        return stock_data
    except Exception as e:
        print(f"Error loading stock data: {str(e)}")
        raise


def validate_data_quality(stock_data):
    """Validate data quality"""
    try:
        # Check for missing values
        if stock_data['Close'].isnull().any():
            print("Warning: Found missing values in Close prices")
            stock_data['Close'].fillna(method='ffill', inplace=True)

        # Check for duplicates
        duplicates = stock_data.index.duplicated()
        if duplicates.any():
            print(f"Warning: Found {duplicates.sum()} duplicate dates")
            stock_data = stock_data[~duplicates]

        # Check for gaps in dates
        date_range = pd.date_range(start=stock_data.index.min(),
                                   end=stock_data.index.max(),
                                   freq='B')  # Business Day frequency
        missing_dates = date_range.difference(stock_data.index)
        if not missing_dates.empty:  # Check if the DatetimeIndex is empty
            print(f"Warning: Found {len(missing_dates)} missing business days")

        return True
    except Exception as e:
        print(f"Error validating data: {str(e)}")
        return False


# 'days' param not used here, consider removing
def prepare_prediction_data(stock_data, days):
    """Prepare data with business day handling"""
    try:
        # Create complete date range with business days
        full_date_range = pd.date_range(
            start=stock_data.index.min(),
            end=stock_data.index.max(),
            freq='B'  # Business days only
        )

        # Reindex data to include all business days
        temp_stock_data = stock_data.reindex(
            full_date_range)  # Use a temporary variable

        # Forward fill for holidays (use last known price)
        temp_stock_data['Close'] = temp_stock_data['Close'].fillna(
            method='ffill')

        # Backward fill for any remaining gaps
        temp_stock_data['Close'] = temp_stock_data['Close'].fillna(
            method='bfill')

        if temp_stock_data['Close'].isnull().any():
            raise ValueError(
                "Data still contains NaNs after ffill and bfill. Check input data.")

        # Scale data
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(
            temp_stock_data[['Close']].values.reshape(-1, 1))

        # Create the prediction sequence
        X_predict = scaled_data[-SEQUENCE_LENGTH:
                                ].reshape(1, SEQUENCE_LENGTH, 1)

        return X_predict, scaler

    except Exception as e:
        print(f"Error preparing prediction data: {str(e)}")
        raise


def generate_predictions(model_instance, X_predict, scaler, days_to_predict):
    """Generate price predictions"""
    try:
        predictions = []
        current_batch = X_predict.copy()

        # Match training volatility (simplified approach)
        base_noise = 0.001  # Small base noise

        for _ in range(days_to_predict):
            # Get prediction
            current_pred_scaled = model_instance.predict(
                current_batch, verbose=0)[0]

            # Add controlled noise based on prediction confidence (simplified)
            # The original 'confidence = model.predict(...)' is redundant if model is deterministic here.
            # This noise logic is a bit arbitrary; consider if it's truly reflecting "confidence"
            # or just adding randomness. For simplicity, let's make noise factor smaller or fixed.
            # * (1 - current_pred_scaled[0]) # Example of varying noise
            noise_factor = base_noise
            noise = np.random.normal(0, noise_factor)

            # Add noise and append prediction (ensure it's within scaled bounds [0,1] if necessary)
            pred_with_noise_scaled = current_pred_scaled + noise
            # Clip to [0,1] after adding noise
            pred_with_noise_scaled = np.clip(pred_with_noise_scaled, 0, 1)

            predictions.append(pred_with_noise_scaled[0])

            # Update sequence for next prediction
            current_batch = np.roll(current_batch, -1, axis=1)
            current_batch[0, -1, 0] = pred_with_noise_scaled[0]

        # Convert back to original scale
        predictions_array = np.array(predictions).reshape(-1, 1)
        predicted_prices_unscaled = scaler.inverse_transform(predictions_array)

        return predicted_prices_unscaled.flatten()

    except Exception as e:
        print(f"Error generating predictions: {str(e)}")
        raise


def train_model(stock_data_df):
    """Train LSTM model"""
    try:
        # Prepare data
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(stock_data_df[['Close']].values)

        # Create sequences
        x_train_list = []
        y_train_list = []
        for i in range(SEQUENCE_LENGTH, len(scaled_data), STEP):
            x_train_list.append(scaled_data[i-SEQUENCE_LENGTH:i])
            y_train_list.append(scaled_data[i])

        x_train_np, y_train_np = np.array(x_train_list), np.array(y_train_list)

        # Split data
        train_size = int(len(x_train_np) * TRAIN_SPLIT_RATIO)
        x_train_split, x_val_split = x_train_np[:
                                                train_size], x_train_np[train_size:]
        y_train_split, y_val_split = y_train_np[:
                                                train_size], y_train_np[train_size:]

        # Build and train model
        model_instance = build_model()

        # Add early stopping
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=5,  # Consider increasing patience if model stops too early
            restore_best_weights=True,
            verbose=1
        )

        # Train model
        history = model_instance.fit(
            x_train_split, y_train_split,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_data=(x_val_split, y_val_split),
            callbacks=[early_stopping],
            verbose=1
        )

        # Save model
        model_instance.save(MODEL_PATH)
        print(f"Model trained and saved to {MODEL_PATH}")
        return model_instance, history

    except Exception as e:
        print(f"Error training model: {str(e)}")
        raise


# Global model variable
model = None


def load_global_model():
    global model
    try:
        print("Attempting to load model...")
        if os.path.exists(MODEL_PATH):
            model = load_model(MODEL_PATH)
            if model is None:  # Should not happen if load_model doesn't raise error
                raise ValueError("Model loading returned None")
            print("Model loaded successfully")
        else:
            print(
                f"Model file {MODEL_PATH} not found. Training a new model...")
            stock_data_for_training = load_stock_data()  # Load data to train
            model, history = train_model(stock_data_for_training)
            if model:
                print("New model trained and loaded.")
                monitor_training(history)  # Optional: monitor after training
            else:
                raise Exception("Failed to train a new model.")

    except Exception as e:
        print(f"Critical error loading or training model: {str(e)}")
        print("Application might not function correctly without a model.")
        model = None  # Ensure model is None if loading/training fails


load_global_model()  # Load or train model at startup


def monitor_training(history):
    """Monitor training for overfitting"""
    if not history:
        print("No training history to monitor.")
        return

    train_loss = history.history.get('loss', [])
    val_loss = history.history.get('val_loss', [])

    if not train_loss or not val_loss:
        print("Training or validation loss not found in history.")
        return

    # Check if validation loss increases while training loss decreases
    is_overfitting = False
    # Check last few epochs for overfitting trend, e.g., last 3-5 epochs from patience
    check_range = min(5, len(val_loss))
    if check_range > 1:
        for i in range(len(val_loss) - check_range + 1, len(val_loss)):
            if val_loss[i] > val_loss[i-1] and train_loss[i] < train_loss[i-1]:
                is_overfitting = True
                break

    if is_overfitting:
        print("Warning: Model shows signs of overfitting in later epochs.")
        print("Consider: Increasing dropout rate, reducing model complexity, or more data.")
    else:
        print("Training monitoring: No clear signs of overfitting in later epochs.")


def calculate_mape(stock_data_df, train_split_ratio_for_mape):
    """Calculate MAPE using same method as training"""
    try:
        if model is None:
            raise ValueError("Model is not loaded, cannot calculate MAPE.")

    
        # Pastikan kolom tanggal adalah datetime dan menjadi index
        if 'Date' in stock_data_df.columns:
            stock_data_df['Date'] = pd.to_datetime(stock_data_df['Date'])
            stock_data_df.set_index('Date', inplace=True)
        
        # Lakukan interpolasi sama seperti di create_model.py
        stock_data_df = stock_data_df.asfreq('B')
        stock_data_df.interpolate(method='linear', inplace=True)
        # ---------------------------------------------

        scaler = MinMaxScaler(feature_range=(0, 1))
        # Ensure we use the 'Close' prices from the DataFrame
        scaled_data = scaler.fit_transform(
            stock_data_df[['Close']].values.reshape(-1, 1))

        # Create sequences exactly like training
        x_data_list = []
        y_data_list = []

        for i in range(SEQUENCE_LENGTH, len(scaled_data), STEP):  # Use STEP here
            x_data_list.append(scaled_data[i-SEQUENCE_LENGTH:i])
            y_data_list.append(scaled_data[i])

        if not x_data_list:  # If not enough data to form sequences
            print("Warning: Not enough data to form sequences for MAPE calculation.")
            return 100.0  # Return high MAPE

        x_data_np = np.array(x_data_list)
        y_data_np = np.array(y_data_list)

        # Use exact same train-test split logic as in training for evaluation
        split_index = int(len(x_data_np) * train_split_ratio_for_mape)

        # We want MAPE on the "test" part of this data
        x_test_mape = x_data_np[split_index:]
        y_test_mape = y_data_np[split_index:]

        if len(x_test_mape) == 0:
            print("Warning: Test set for MAPE is empty - adjust train split or get more data. Using last few samples if available.")
            if len(x_data_np) > 0:
                fallback_samples = min(len(x_data_np), 5)
                x_test_mape = x_data_np[-fallback_samples:]
                y_test_mape = y_data_np[-fallback_samples:]
            else:
                return 100.0  # High MAPE if no data

        if len(x_test_mape) == 0:
            print("Still no test data for MAPE. Returning high MAPE.")
            return 100.0

        # Generate predictions
        predictions_scaled = model.predict(x_test_mape, verbose=0)

        # Convert predictions back to original scale
        inv_predictions = scaler.inverse_transform(predictions_scaled)
        inv_y_test = scaler.inverse_transform(y_test_mape.reshape(-1, 1))

        # Calculate MAPE
        mask = inv_y_test != 0
        mape = np.mean(
            np.abs((inv_y_test[mask] - inv_predictions[mask]) / inv_y_test[mask])) * 100

        return float(f"{mape:.4f}")

    except Exception as e:
        print(f"Error calculating MAPE: {str(e)}")
        return None  # Or a default high MAPE value like 100.0


def generate_trend_plot(stock_data_df, future_dates_pd, predicted_prices_np, start_date_dt, end_date_dt):
    """Generate historical trend and prediction plot"""
    plt.style.use('fivethirtyeight')  # Reset to consistent style
    plt.figure(figsize=(15, 8))

    # Filter historical data based on input range
    historical_data = stock_data_df[(stock_data_df.index >= start_date_dt) & (
        stock_data_df.index <= end_date_dt)]

    if historical_data.empty:
        print("Warning: No historical data in the selected range for trend plot.")
        # Plot all historical data if range is empty
        historical_data = stock_data_df

    # Plot historical data
    plt.plot(historical_data.index,
             historical_data['Close'], label='Data Historis', color='blue', linewidth=1.5)

    # Create connection point if there's historical data and predictions
    if not historical_data.empty and len(predicted_prices_np) > 0:
        connection_dates = pd.to_datetime(np.concatenate(
            # Ensure future_dates_pd is array-like for concat
            [historical_data.index[-1:], future_dates_pd.values]
        ))
        connection_prices = np.concatenate(
            [historical_data['Close'].iloc[-1:], predicted_prices_np]
        )
        # Plot prediction line
        plt.plot(connection_dates, connection_prices,
                 label='Prediksi', color='orange', linewidth=1.5, linestyle='--')
    elif len(predicted_prices_np) > 0:  # Only predictions
        plt.plot(future_dates_pd, predicted_prices_np,
                 label='Prediksi', color='orange', linewidth=1.5, linestyle='--')

    # Customize plot
    plt.title('Trend Historis dan Prediksi Harga Saham', fontsize=14, pad=20)
    plt.xlabel('Tanggal', fontsize=12)
    plt.ylabel('Harga (IDR)', fontsize=12)

    # Dynamic y-axis range
    all_plot_prices = []
    if not historical_data.empty:
        all_plot_prices.extend(historical_data['Close'].values)
    if len(predicted_prices_np) > 0:
        all_plot_prices.extend(predicted_prices_np)

    if all_plot_prices:  # Check if there's anything to plot for range
        plt.ylim(np.min(all_plot_prices) * 0.95,
                 np.max(all_plot_prices) * 1.05)

    # Format axes
    plt.gca().yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, p: '{:,.0f}'.format(x)))
    plt.xticks(rotation=45)

    # Customize grid and style
    plt.grid(True, linestyle='--', alpha=0.7)  # Make grid more visible
    plt.legend(fontsize=10)
    plt.style.use('fivethirtyeight')  # Ensure style consistency

    # Save plot
    plt.tight_layout()
    buf = io.BytesIO()
    # Use a neutral background for general plot, specific themes for others if needed
    plt.savefig(buf, format='png', dpi=300, bbox_inches='tight')
    plt.close()
    buf.seek(0)
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"


def generate_future_prediction_plot(stock_data_df, future_dates_pd, predicted_prices_np, start_date_dt, end_date_dt, for_download=False):
    """Generate future prediction plot with improved visibility for dark theme"""
    plt.style.use('dark_background')  # Apply dark theme
    # Create figure object to ensure it's new
    fig = plt.figure(figsize=(15, 8))

    try:
        # Filter historical data for display (e.g., last N days before prediction start)
        # The start_date_dt and end_date_dt from form might be for overall trend,
        # For prediction plot, usually show recent history + future
        if not stock_data_df.empty and not future_dates_pd.empty:
            # Display, for example, last 60 days of history before prediction for context
            display_history_start_date = future_dates_pd.min() - pd.Timedelta(days=60)
            historical_data_display = stock_data_df[
                (stock_data_df.index >= display_history_start_date) &
                # History up to prediction start
                (stock_data_df.index < future_dates_pd.min())
            ]
        else:  # Fallback if no future dates or stock data
            historical_data_display = stock_data_df[
                (stock_data_df.index >= start_date_dt) &
                (stock_data_df.index <= end_date_dt)
            ]

        if historical_data_display.empty and not stock_data_df.empty:  # If selected range is bad, show last few
            historical_data_display = stock_data_df.tail(60)

        # Plot historical data if available
        if not historical_data_display.empty:
            plt.plot(historical_data_display.index,
                     historical_data_display['Close'],
                     label='Data Historis (Terbaru)',
                     color='#3b82f6',  # Bright blue
                     linewidth=1.5)

            # Create smooth connection
            last_actual_price = historical_data_display['Close'].iloc[-1]
            connection_dates_plot = pd.to_datetime(np.concatenate(
                [historical_data_display.index[-1:], future_dates_pd.values]
            ))
            # Adjust first prediction for visual continuity if desired, but can be misleading.
            # Original prediction is based on model; adjusting it changes the "raw" prediction.
            # For now, let's plot raw predictions and connect them.
            connection_prices_plot = np.concatenate(
                [np.array([last_actual_price]), predicted_prices_np]
            )
            plt.plot(connection_dates_plot,
                     connection_prices_plot,
                     label='Prediksi',
                     color='#f59e0b',  # Bright orange
                     linewidth=1.5,
                     linestyle='--')  # Dashed for prediction
        elif len(predicted_prices_np) > 0:  # Only predictions if no historical to show
            plt.plot(future_dates_pd,
                     predicted_prices_np,
                     label='Prediksi',
                     color='#f59e0b',
                     linewidth=1.5,
                     linestyle='--')

        # Customize plot with improved visibility
        title_days = len(future_dates_pd) if not future_dates_pd.empty else len(
            predicted_prices_np)
        plt.title(f'Prediksi Harga Saham {title_days} Hari Kedepan',
                  fontsize=14, pad=20, color='white')
        plt.xlabel('Tanggal', fontsize=12, color='white')
        plt.ylabel('Harga (IDR)', fontsize=12, color='white')

        # Dynamic y-axis range based on plotted data
        all_prices_plot = []
        if not historical_data_display.empty:
            all_prices_plot.extend(historical_data_display['Close'].values)
        if len(predicted_prices_np) > 0:
            all_prices_plot.extend(predicted_prices_np)

        if all_prices_plot:
            margin = (np.max(all_prices_plot) -
                      np.min(all_prices_plot)) * 0.10  # 10% margin
            plt.ylim(np.min(all_prices_plot) - margin,
                     np.max(all_prices_plot) + margin)

        # Format axes with white text
        plt.gca().yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, p: '{:,.0f}'.format(x)))
        plt.tick_params(axis='x', colors='white', rotation=45)
        plt.tick_params(axis='y', colors='white')

        # Customize grid and legend
        plt.grid(True, linestyle='--', alpha=0.2)
        plt.legend(fontsize=10, facecolor='#374151',
                   edgecolor='none', labelcolor='white')

        # Set figure background color
        plt.gca().set_facecolor('#1f2937')  # Dark background for axes
        plt.gcf().patch.set_facecolor('#1f2937')  # Dark background for figure

        plt.tight_layout()
        if for_download:  # If for download, return the plt object
            return plt
        else:  # For web display, return base64 string
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=300, bbox_inches='tight',
                        facecolor=fig.get_facecolor(), edgecolor='none')  # Use figure's facecolor
            plt.close(fig)  # Close the specific figure
            buf.seek(0)
            return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

    except Exception as e:
        print(f"Error generating future prediction plot: {str(e)}")
        plt.close(fig)  # Ensure figure is closed on error
        return None


def generate_moving_average_plot(stock_data_df):
    """Generate moving average plot with dark theme styling"""
    plt.style.use('dark_background')  # Apply dark theme
    fig = plt.figure(figsize=(15, 8))  # Create figure object

    try:
        # Calculate moving averages
        ma_100 = stock_data_df['Close'].rolling(window=100).mean()
        ma_365 = stock_data_df['Close'].rolling(window=365).mean()

        # Plot data
        plt.plot(stock_data_df.index,
                 stock_data_df['Close'],
                 label='Harga Penutupan',  # Changed label for clarity
                 color='#3b82f6',  # Bright blue
                 linewidth=1.5)
        plt.plot(stock_data_df.index,  # Use stock_data_df.index which is DateTimeIndex
                 ma_100,
                 label='MA-100 Hari',  # Changed label
                 color='#10b981',  # Bright green
                 linewidth=1.5,
                 linestyle='--')
        plt.plot(stock_data_df.index,  # Use stock_data_df.index
                 ma_365,
                 label='MA-365 Hari',  # Changed label
                 color='#ef4444',  # Bright red
                 linewidth=1.5,
                 linestyle='--')

        # Customize plot
        plt.title('Analisis Moving Average Harga Saham',  # Changed title
                  fontsize=14, pad=20, color='white')
        plt.xlabel('Tanggal', fontsize=12, color='white')
        plt.ylabel('Harga (IDR)', fontsize=12, color='white')

        # Format axes
        plt.gca().yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, p: '{:,.0f}'.format(x)))
        plt.tick_params(axis='x', colors='white', rotation=45)
        plt.tick_params(axis='y', colors='white')

        # Customize grid and legend
        plt.grid(True, linestyle='--', alpha=0.2)
        plt.legend(fontsize=10,
                   facecolor='#374151',
                   edgecolor='none',
                   labelcolor='white',  # Make legend text white
                   loc='upper left')

        # Set figure background
        plt.gca().set_facecolor('#1f2937')
        plt.gcf().patch.set_facecolor('#1f2937')

        # Save plot
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=300, bbox_inches='tight',
                    facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close(fig)  # Close the specific figure
        buf.seek(0)
        return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

    except Exception as e:
        print(f"Error generating MA plot: {str(e)}")
        plt.close(fig)  # Ensure figure is closed on error
        return None


def get_trading_recommendation(pred_prices_np, hist_prices_np, current_mape):
    """Generate AI trading recommendation based on multiple factors"""
    try:
        # Need at least 5 historical for momentum
        if len(hist_prices_np) < 5 or len(pred_prices_np) == 0:
            return {
                'category': "TAHAN", 'confidence': "RENDAH", 'risk': "TINGGI",
                'price_change_pct': 0.0, 'mape': current_mape if current_mape is not None else 100.0,
                'volatility': 0.0, 'momentum': 0.0,
                'reason': "Data historis atau prediksi tidak cukup untuk rekomendasi."
            }

        # Calculate price changes
        initial_price = hist_prices_np[-1]
        # Last predicted price for the horizon
        final_price = pred_prices_np[-1]
        price_change_pct = ((final_price - initial_price) /
                            initial_price) * 100 if initial_price else 0

        # Calculate price momentum (last 5 days of historical data)
        recent_momentum = ((hist_prices_np[-1] - hist_prices_np[-5]) /
                           hist_prices_np[-5]) * 100 if hist_prices_np[-5] else 0

        # Calculate prediction volatility (std dev of predicted prices as % of mean predicted price)
        pred_price_mean = np.mean(pred_prices_np)
        volatility = (np.std(pred_prices_np) / pred_price_mean) * \
            100 if pred_price_mean else 0

        # Handle None MAPE
        if current_mape is None:
            current_mape = 100.0  # Assign a high MAPE if calculation failed

        # Decision logic based on multiple factors
        category = "TAHAN"  # Default
        confidence = "RENDAH"  # Default
        reason = "Akurasi prediksi rendah atau sinyal tidak jelas, disarankan menunggu."  # Default

        if current_mape <= 3.0:  # High accuracy prediction
            confidence = "TINGGI"
            if price_change_pct > 2.0 and recent_momentum > 0.5:  # Stronger buy signal
                category = "BELI"
                reason = f"Prediksi akurat (MAPE {current_mape:.2f}%) dengan tren kenaikan kuat ({price_change_pct:+.2f}%) dan momentum positif ({recent_momentum:+.2f}%)."
            elif price_change_pct < -2.0 and recent_momentum < -0.5:  # Stronger sell signal
                category = "JUAL"
                reason = f"Prediksi akurat (MAPE {current_mape:.2f}%) dengan tren penurunan kuat ({price_change_pct:+.2f}%) dan momentum negatif ({recent_momentum:+.2f}%)."
            else:
                category = "TAHAN"
                reason = f"Prediksi akurat (MAPE {current_mape:.2f}%) namun pergerakan harga ({price_change_pct:+.2f}%) atau momentum ({recent_momentum:+.2f}%) netral."

        elif current_mape <= 5.0:  # Moderate accuracy
            confidence = "SEDANG"
            if price_change_pct > 3.0 and recent_momentum > 1.0:  # Slightly higher threshold for moderate accuracy
                category = "BELI"
                reason = f"Tren kenaikan ({price_change_pct:+.2f}%) terlihat dengan akurasi prediksi sedang (MAPE {current_mape:.2f}%)."
            elif price_change_pct < -3.0 and recent_momentum < -1.0:
                category = "JUAL"
                reason = f"Tren penurunan ({price_change_pct:+.2f}%) terlihat dengan akurasi prediksi sedang (MAPE {current_mape:.2f}%)."
            else:
                category = "TAHAN"
                reason = f"Pergerakan harga ({price_change_pct:+.2f}%) moderat atau momentum ({recent_momentum:+.2f}%) netral dengan akurasi prediksi sedang (MAPE {current_mape:.2f}%)."
        # Default for current_mape > 5.0 is already set (TAHAN, RENDAH)

        # Risk assessment based on volatility and MAPE
        if volatility > 7 or current_mape > 7:  # Increased volatility threshold for high risk
            risk = "TINGGI"
        elif volatility > 4 or current_mape > 5:  # Increased volatility threshold for medium risk
            risk = "SEDANG"
        else:
            risk = "RENDAH"

        return {
            'category': category,
            'confidence': confidence,
            'risk': risk,
            'price_change_pct': float(f"{price_change_pct:.2f}"),
            'mape': float(f"{current_mape:.2f}"),
            'volatility': float(f"{volatility:.2f}"),
            'momentum': float(f"{recent_momentum:.2f}"),
            'reason': reason
        }

    except Exception as e:
        print(f"Error in trading recommendation: {str(e)}")
        return {
            'category': "TAHAN", 'confidence': "RENDAH", 'risk': "TINGGI",
            'price_change_pct': 0.0, 'mape': current_mape if current_mape is not None else 100.0,
            'volatility': 0.0, 'momentum': 0.0,
            'reason': "Error dalam analisis rekomendasi. Gunakan dengan hati-hati."
        }


# Not used by routes, for analysis
def evaluate_training_periods(stock_data_df):
    """Compare different training periods performance"""
    # This function would require retraining the model for each period, which is computationally intensive
    # For now, it's a placeholder or would need significant rework to be meaningful without retraining
    print("Warning: evaluate_training_periods is a placeholder and does not perform full retraining for evaluation.")
    try:
        periods = {
            '7d': 7, '1m': 30, '1y': 365, 'all': len(stock_data_df)
        }
        results = {}
        # Fallback: Use the globally loaded model for all evaluations
        if model is None:
            print("Model not loaded. Cannot evaluate training periods.")
            return None

        for period_name, days_in_period in periods.items():
            if days_in_period < SEQUENCE_LENGTH + STEP:  # Ensure enough data for at least one sequence + prediction
                print(
                    f"Skipping period {period_name}, not enough data ({days_in_period} days).")
                continue

            train_data = stock_data_df.tail(days_in_period)
            period_results = {}
            horizons = [7, 14, 30]  # Prediction horizons

            for horizon in horizons:
                if len(train_data) < SEQUENCE_LENGTH:  # Not enough data for initial X_predict
                    period_results[f'{horizon}d_mape'] = 100.0  # High MAPE
                    continue

                # This uses the *globally trained model* on potentially *different data slices*
                # It doesn't retrain the model on `train_data`
                X_pred_eval, scaler_eval = prepare_prediction_data(
                    train_data, horizon)  # Pass horizon to prepare_prediction_data
                # pred_eval = generate_predictions(model, X_pred_eval, scaler_eval, horizon) # Use global model

                # MAPE calculation should be on the test split of 'train_data'
                # TRAIN_SPLIT_RATIO for consistency
                mape_eval = calculate_mape(train_data, TRAIN_SPLIT_RATIO)
                period_results[f'{horizon}d_mape'] = mape_eval if mape_eval is not None else 100.0
            results[period_name] = period_results
        return results
    except Exception as e:
        print(f"Error evaluating training periods: {str(e)}")
        return None


def analyze_training_periods(results_dict):  # Not used by routes
    """Analyze which training period performs best based on results"""
    if not results_dict:
        return {'period': 'N/A', 'mape': float('inf'), 'reason': 'No results to analyze.'}

    best_period_info = {'period': None, 'mape': float('inf'), 'reason': ''}
    for period, metrics in results_dict.items():
        # Filter out None or high default MAPE values before averaging
        valid_mapes = [v for k, v in metrics.items() if k.endswith(
            'mape') and v is not None and v < 100.0]
        if not valid_mapes:
            avg_mape = float('inf')
        else:
            avg_mape = sum(valid_mapes) / len(valid_mapes)

        if avg_mape < best_period_info['mape']:
            best_period_info = {'period': period, 'mape': avg_mape}

    if best_period_info['period'] is None:
        best_period_info['reason'] = "Could not determine best period from available MAPE scores."
    else:
        best_period_info[
            'reason'] = f"Period '{best_period_info['period']}' has the lowest average MAPE ({best_period_info['mape']:.2f}%) across prediction horizons."
    return best_period_info


@app.route("/")
@app.route("/index")
def index():
    return render_template("index.html", title="Beranda")


@app.route("/bbri")
def bbri():
    return render_template("bbri.html", title="BBRI")


@app.route("/lstm")
def lstm():
    return render_template("lstm.html", title="LSTM")


@app.route("/input")
def input():  # Renamed to avoid conflict with built-in 'input'
    return render_template("input.html", title="Input Prediksi")


def store_prediction_data_globally(dates_pd, prices_np, data_list):
    """Store prediction data globally (use with caution for concurrency)"""
    global future_dates, predicted_prices, prediction_data
    future_dates = dates_pd
    predicted_prices = prices_np
    prediction_data = data_list


@app.route("/prediksi", methods=["POST"])
def prediksi():
    if model is None:
        return render_template("input.html", error="Model tidak tersedia. Silakan coba lagi nanti.", title="Input Prediksi")
    try:
        stock_data_df = load_stock_data()
        days_to_predict_form = int(request.form.get('days-predict', 7))

        # PERBAIKAN: Validasi ini disesuaikan dengan form (1-30 hari)
        if not (1 <= days_to_predict_form <= 30):
            return render_template("input.html", error="Periode prediksi harus antara 1 sampai 30 hari.", title="Input Prediksi")

        start_date_str = request.form.get('start-date')
        end_date_str = request.form.get('end-date')

        if not all([start_date_str, end_date_str]):
            end_date_dt = stock_data_df.index.max()
            start_date_dt = end_date_dt - pd.Timedelta(days=365)
            print(
                "Warning: Start or end date not provided. Defaulting to last 1 year for historical display.")
        else:
            try:
                start_date_dt = pd.to_datetime(start_date_str)
                end_date_dt = pd.to_datetime(end_date_str)
            except ValueError:
                return render_template("input.html", error="Format tanggal tidak valid.", title="Input Prediksi")

        if start_date_dt >= end_date_dt:
            return render_template("input.html", error="Tanggal awal harus sebelum tanggal akhir.", title="Input Prediksi")

        # DIHAPUS: Validasi yang membatasi hanya 7, 14, 30 hari
        # if days_to_predict_form not in [7, 14, 30]:
        #     return render_template("input.html", error="Periode prediksi harus 7, 14, atau 30 hari.", title="Input Prediksi")

        plot_start_date = max(start_date_dt, stock_data_df.index.min())
        plot_end_date = min(end_date_dt, stock_data_df.index.max())

        # DIHAPUS: Pengambilan 'train-split' dari form karena tidak ada di input.html
        # train_split_form = float(request.form.get('train-split', str(TRAIN_SPLIT_RATIO)))

        X_predict_seq, scaler_obj = prepare_prediction_data(
            stock_data_df, days_to_predict_form)
        predicted_prices_result = generate_predictions(
            model, X_predict_seq, scaler_obj, days_to_predict_form)

        last_hist_date = stock_data_df.index[-1]
        future_dates_result = pd.date_range(
            start=last_hist_date + pd.offsets.BDay(),
            periods=days_to_predict_form,
            freq='B'
        )

        # PERBAIKAN: Menggunakan konstanta langsung untuk MAPE
        mape_value = calculate_mape(stock_data_df, TRAIN_SPLIT_RATIO)
        if mape_value is None:
            mape_value = 100.0

        accuracy_val = float(
            f"{(100 - mape_value):.2f}") if mape_value <= 100 else 0.0

        recommendation_details = get_trading_recommendation(
            predicted_prices_result,
            stock_data_df['Close'].values,
            mape_value
        )

        recommendation_details.update({
            # Menggunakan konstanta
            'train_split_display': float(f"{TRAIN_SPLIT_RATIO*100:.0f}"),
            'mape': mape_value,
            'accuracy': accuracy_val,
            'lstm_layers': "2 (256 units -> 128 units)",
            'epochs': EPOCHS,
            'batch_size': BATCH_SIZE
        })

        plots_dict = {
            'prediction': generate_future_prediction_plot(
                stock_data_df, future_dates_result, predicted_prices_result, plot_start_date, plot_end_date
            ),
            'trend': generate_trend_plot(
                stock_data_df, future_dates_result, predicted_prices_result, plot_start_date, plot_end_date
            )
        }

        prediction_table_data = []
        prev_price_for_change = stock_data_df['Close'].iloc[-1] if not stock_data_df.empty else predicted_prices_result[0]

        for i, date_val in enumerate(future_dates_result):
            current_price_val = predicted_prices_result[i]
            change_pct = ((current_price_val - prev_price_for_change) /
                          prev_price_for_change) * 100 if prev_price_for_change else 0

            current_day_volatility = 0.0
            if i >= 4:
                recent_predicted_prices = predicted_prices_result[max(
                    0, i-4):i+1]
                if len(recent_predicted_prices) > 1 and np.mean(recent_predicted_prices) != 0:
                    current_day_volatility = (
                        np.std(recent_predicted_prices) / np.mean(recent_predicted_prices)) * 100

            prediction_table_data.append({
                'date': date_val.strftime('%Y-%m-%d'),
                'price': float(current_price_val),
                'change': float(f"{change_pct:.2f}"),
                'volatility': float(f"{current_day_volatility:.2f}")
            })
            prev_price_for_change = current_price_val

        store_prediction_data_globally(
            future_dates_result, predicted_prices_result, prediction_table_data)

        last_date_display = last_hist_date.strftime('%d %B %Y')
        current_time_display = datetime.now().strftime('%H:%M:%S')
        current_date_display = datetime.now().strftime('%d %B %Y')

        # <<<<<<<<<<<<<<<< PERBAIKAN UTAMA DI SINI >>>>>>>>>>>>>>>>>
        return render_template(
            "prediksi.html",
            prediction_data=prediction_table_data,  # Variabel tabel yang benar
            plots=plots_dict,  # Menggunakan nama variabel yang benar
            recommendation=recommendation_details,  # Menggunakan nama variabel yang benar
            days=days_to_predict_form,
            last_date=last_date_display,
            current_time=current_time_display,
            current_date=current_date_display,
            title=f"Prediksi {days_to_predict_form} Hari Kedepan"
        )
    # ... sisa blok except
    except FileNotFoundError as e:
        print(f"Data file error: {str(e)}")
        return render_template("input.html", error=f"File data tidak ditemukan: {DATA_PATH}", title="Input Prediksi")
    except ValueError as e:
        print(f"Value error during prediction: {str(e)}")
        return render_template("input.html", error=f"Kesalahan input atau data: {str(e)}", title="Input Prediksi")
    except Exception as e:
        print(f"General error in prediction route: {str(e)}")
        import traceback
        traceback.print_exc()
        return render_template("input.html", error="Terjadi kesalahan internal dalam melakukan prediksi.", title="Input Prediksi")


@app.route("/hasil")
def hasil():
    try:
        stock_data_df = load_stock_data()
        ma_plot_base64 = generate_moving_average_plot(stock_data_df)

        # Optionally, perform training period analysis if desired for this page
        # eval_results = evaluate_training_periods(stock_data_df)
        # best_period_analysis = analyze_training_periods(eval_results)
        # print(f"Best training period analysis: {best_period_analysis}")

        return render_template(
            "hasil.html",
            ma_plot=ma_plot_base64,
            # best_period_info=best_period_analysis, # If you want to display this
            title="Hasil Analisis Saham"  # More descriptive title
        )
    except FileNotFoundError as e:
        print(f"Data file error in hasil route: {str(e)}")
        return render_template("error.html", error_message=f"File data tidak ditemukan: {DATA_PATH}", title="Error")
    except Exception as e:
        print(f"Error in hasil route: {str(e)}")
        import traceback
        traceback.print_exc()
        return render_template("error.html", error_message="Terjadi kesalahan dalam menghasilkan analisis.", title="Error")


@app.route("/beranda")  # Should be '/beranda' not just 'beranda'
def beranda():
    return redirect(url_for('index'))


@app.route('/download-plot/<plot_type>')
def download_plot(plot_type):
    """Handle plot download requests more robustly"""
    global future_dates, predicted_prices  # Access globals

    try:
        stock_data_df = load_stock_data()  # Load fresh stock data

        if plot_type == 'prediction':
            if future_dates is None or predicted_prices is None:
                return "Data prediksi tidak tersedia. Harap jalankan prediksi terlebih dahulu.", 404

            # Use the dedicated function for generating plot, setting for_download=True
            # Determine a sensible start/end for historical context if not available globally
            # For download, we might want a fixed historical window or one related to prediction.
            # Here, using a default of last 1 year of actual data as context.
            hist_end_for_plot = stock_data_df.index.max()
            hist_start_for_plot = hist_end_for_plot - pd.Timedelta(days=365)

            plt_obj = generate_future_prediction_plot(
                stock_data_df,
                future_dates,
                predicted_prices,
                hist_start_for_plot,  # Example start date for historical context
                hist_end_for_plot,   # Example end date for historical context
                for_download=True
            )

            if plt_obj is None:
                return "Gagal membuat grafik untuk diunduh.", 500

            buf = io.BytesIO()
            plt_obj.savefig(buf, format='png', dpi=300, bbox_inches='tight',
                            facecolor=plt_obj.gcf().get_facecolor())
            buf.seek(0)
            plt_obj.close()  # Close the figure associated with plt_obj

            return send_file(
                buf,
                mimetype='image/png',
                as_attachment=True,
                download_name=f'BBRI_prediction_plot_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
            )
        # Add other plot types if needed
        # elif plot_type == 'ma_plot':
        #     # Similar logic for MA plot
        #     pass
        else:
            return "Tipe plot tidak valid.", 400

    except FileNotFoundError:
        return f"File data {DATA_PATH} tidak ditemukan.", 500
    except Exception as e:
        print(f"Error downloading plot '{plot_type}': {str(e)}")
        import traceback
        traceback.print_exc()
        # Ensure matplotlib figures are closed if an error occurs mid-process
        plt.close('all')
        return "Terjadi kesalahan saat membuat grafik untuk diunduh.", 500


# Renamed 'format' to 'export_format'
@app.route('/export-predictions/<export_format>')
def export_predictions(export_format):
    global prediction_data  # Access global

    try:
        if prediction_data is None or not prediction_data:  # Check if None or empty
            return "Data prediksi tidak tersedia untuk diekspor. Harap jalankan prediksi terlebih dahulu.", 404

        # Create DataFrame from the globally stored list of dicts
        df = pd.DataFrame(prediction_data)
        df = df.sort_values('date')  # Ensure sorted by date

        # Sanitize 'price', 'change', 'volatility' for float conversion
        for col in ['price', 'change', 'volatility']:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if export_format == 'xlsx':
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                df.to_excel(writer, sheet_name='Prediksi BBRI', index=False)
                workbook = writer.book
                worksheet = writer.sheets['Prediksi BBRI']

                # Add formatting (example)
                header_format = workbook.add_format({
                    'bold': True, 'align': 'center', 'valign': 'vcenter',
                    'fg_color': '#1f2937', 'font_color': 'white', 'border': 1
                })
                money_format = workbook.add_format(
                    {'num_format': '#,##0.00', 'border': 1})
                percent_format = workbook.add_format(
                    {'num_format': '0.00"%"', 'border': 1})  # For percentage display
                date_format = workbook.add_format(
                    {'num_format': 'yyyy-mm-dd', 'border': 1})

                # Write headers with format
                for col_num, value in enumerate(df.columns.values):
                    worksheet.write(0, col_num, value, header_format)

                # Apply formats to columns (adjust column letters/indices as per your df)
                worksheet.set_column('A:A', 15, date_format)  # Date
                worksheet.set_column('B:B', 20, money_format)  # Price
                worksheet.set_column('C:C', 18, percent_format)  # Change
                worksheet.set_column('D:D', 18, percent_format)  # Volatility

                # Auto-fit columns (approximate)
                for i, col in enumerate(df.columns):
                    column_len = max(df[col].astype(
                        str).map(len).max(), len(col)) + 2
                    worksheet.set_column(i, i, column_len)

            output.seek(0)
            return send_file(
                output,
                mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                as_attachment=True,
                download_name=f'BBRI_predictions_{timestamp}.xlsx'
            )

        elif export_format == 'pdf':
            pdf = FPDF()
            pdf.add_page()
            pdf.set_auto_page_break(auto=True, margin=15)

            # Add title
            pdf.set_font('Arial', 'B', 16)
            pdf.cell(0, 10, 'Prediksi Harga Saham BBRI', 0, 1, 'C')
            pdf.ln(5)

            # Add metadata
            pdf.set_font('Arial', '', 10)
            pdf.cell(
                0, 7, f'Tanggal Laporan: {datetime.now().strftime("%d %B %Y, %H:%M:%S")}', 0, 1)
            pdf.cell(
                0, 7, f'Periode Prediksi: {len(prediction_data)} hari', 0, 1)
            pdf.ln(5)

            # Add table headers
            pdf.set_font('Arial', 'B', 10)
            pdf.set_fill_color(200, 220, 255)  # Light blue fill for header
            col_widths = {'date': 35, 'price': 45,
                          'change': 35, 'volatility': 40}
            header_titles = {
                'date': 'Tanggal', 'price': 'Harga (IDR)', 'change': 'Perubahan (%)', 'volatility': 'Volatilitas (%)'}

            for col_name in df.columns:
                pdf.cell(col_widths[col_name], 10,
                         header_titles[col_name], 1, 0, 'C', fill=True)
            pdf.ln()

            # Add data rows
            pdf.set_font('Arial', '', 9)
            pdf.set_fill_color(240, 240, 240)  # Light grey for alternate rows
            fill_row = False
            for index, row in df.iterrows():
                pdf.cell(col_widths['date'], 8, str(
                    row['date']), 1, 0, 'L', fill=fill_row)
                pdf.cell(
                    col_widths['price'], 8, f"{row['price']:,.2f}", 1, 0, 'R', fill=fill_row)
                pdf.cell(
                    col_widths['change'], 8, f"{row['change']:+.2f}%", 1, 0, 'R', fill=fill_row)
                pdf.cell(col_widths['volatility'], 8,
                         f"{row['volatility']:.2f}%", 1, 0, 'R', fill=fill_row)
                pdf.ln()
                fill_row = not fill_row

            # Generate PDF content into a BytesIO buffer
            pdf_output_bytes = pdf.output(dest='S').encode(
                'latin-1')  # FPDF produces bytes
            output_buffer = io.BytesIO(pdf_output_bytes)
            output_buffer.seek(0)

            return send_file(
                output_buffer,
                mimetype='application/pdf',
                as_attachment=True,
                download_name=f'BBRI_predictions_{timestamp}.pdf'
            )
        else:
            return "Format ekspor tidak valid.", 400

    except FileNotFoundError:  # Should not happen if prediction_data is global
        return "Kesalahan: File data tidak ditemukan saat mencoba ekspor.", 500
    except Exception as e:
        print(f"Error exporting data as {export_format}: {str(e)}")
        import traceback
        traceback.print_exc()
        return f"Terjadi kesalahan saat mengekspor data: {str(e)}", 500


if __name__ == "__main__":
    # Model is loaded globally at startup by load_global_model()
    if model is None:
        print("Model could not be loaded or trained. Application startup failed.")
        # Optionally, exit if model is critical and not loaded
        # exit(1)
    else:
        print("Flask application starting...")
        app.run(debug=True, port=5000)  # debug=False for production

import os
import io
import base64
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from flask import Flask, render_template, request
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta
import json
import yfinance as yf
from flask_frozen import Freezer

# Configure matplotlib
matplotlib.use('Agg')
plt.style.use('fivethirtyeight')

# Initialize Flask app
app = Flask(__name__)

# Global variables
MODEL_PATH = 'model.keras'
DATA_PATH = 'BBRI.JK.NEW.csv'
SEQUENCE_LENGTH = 100
MAX_PREDICTION_DAYS = 30
model = None


def load_model_safe():
    """Load the LSTM model with proper error handling"""
    global model
    try:
        # Check if model file exists
        if not os.path.exists(MODEL_PATH):
            print(
                f"Error: Model file not found at {os.path.abspath(MODEL_PATH)}")
            return None

        # Check if model file is empty
        if os.path.getsize(MODEL_PATH) == 0:
            print("Error: Model file is empty")
            return None

        # Load the model
        print(f"Loading model from {os.path.abspath(MODEL_PATH)}")
        model = load_model(MODEL_PATH, compile=False)
        model.compile(optimizer='adam', loss='mean_squared_error')

        print("Model loaded successfully")
        return model

    except Exception as e:
        print(f"Error loading model: {str(e)}")
        print(f"Current working directory: {os.getcwd()}")
        print(f"Model path: {os.path.abspath(MODEL_PATH)}")
        return None

# Create model test function


def test_model():
    """Test if model can be loaded and make predictions"""
    try:
        # Load model
        test_model = load_model(MODEL_PATH, compile=False)
        test_model.compile(optimizer='adam', loss='mean_squared_error')

        # Create dummy data to test prediction
        dummy_data = np.random.random((1, SEQUENCE_LENGTH, 1))

        # Test prediction
        _ = test_model.predict(dummy_data)
        print("Model test successful!")
        return True
    except Exception as e:
        print(f"Model test failed: {str(e)}")
        return False


# Initialize model when app starts
print("Initializing model...")
model = load_model_safe()

if model is None:
    print("""
    ERROR: Model could not be loaded. Please ensure:
    1. The model file 'model.keras' exists in the current directory
    2. The model file is not corrupted
    3. You have the correct version of TensorFlow installed
    """)
else:
    # Test the model
    if test_model():
        print("Model initialization complete and working!")
    else:
        print("Model loaded but failed testing!")


def save_history(history):
    """Save training history to JSON file"""
    history_dict = {
        'loss': [float(x) for x in history.history['loss']],
        'val_loss': [float(x) for x in history.history['val_loss']]
    }
    with open('model_history.json', 'w') as f:
        json.dump(history_dict, f)


def load_history():
    """Load training history from JSON file"""
    try:
        with open('model_history.json', 'r') as f:
            return json.load(f)
    except:
        return {'loss': [], 'val_loss': []}


def load_stock_data():
    """Load and preprocess stock data, download if needed"""
    try:
        # Try to load existing data
        if os.path.exists(DATA_PATH):
            # Read CSV with specific date parsing
            stock_data = pd.read_csv(DATA_PATH)
            stock_data['Date'] = pd.to_datetime(
                stock_data['Date'], format='mixed', utc=True)

            # Convert to local timezone and remove timezone info
            stock_data['Date'] = stock_data['Date'].dt.tz_localize(None)

            # Check if data needs updating
            last_date = stock_data['Date'].max()
            today = pd.Timestamp.now()

            if last_date.date() < today.date() - timedelta(days=1):
                # Data needs updating
                print("Updating stock data from Yahoo Finance...")
                new_data = download_stock_data(
                    last_date + timedelta(days=1), today)

                if not new_data.empty:
                    # Ensure new data has consistent date format
                    new_data['Date'] = pd.to_datetime(
                        new_data['Date'], format='mixed', utc=True)
                    new_data['Date'] = new_data['Date'].dt.tz_localize(None)

                    # Combine old and new data
                    stock_data = pd.concat([stock_data, new_data])

                    # Remove duplicates if any
                    stock_data = stock_data.drop_duplicates(subset=['Date'])

                    # Sort by date
                    stock_data = stock_data.sort_values('Date')

                    # Save updated data
                    stock_data.to_csv(DATA_PATH, index=False,
                                      date_format='%Y-%m-%d')
                    print("Stock data updated successfully!")
        else:
            # File doesn't exist, download all data
            print("Downloading historical stock data...")
            end_date = datetime.now()
            start_date = end_date - timedelta(days=365*5)  # 5 years of data
            stock_data = download_stock_data(start_date, end_date)

            if not stock_data.empty:
                # Ensure consistent date format
                stock_data['Date'] = pd.to_datetime(
                    stock_data['Date'], format='mixed', utc=True)
                stock_data['Date'] = stock_data['Date'].dt.tz_localize(None)

                # Save new data
                stock_data.to_csv(DATA_PATH, index=False,
                                  date_format='%Y-%m-%d')
                print("Stock data downloaded and saved successfully!")
            else:
                raise ValueError("Failed to download stock data")

        # Set index after ensuring dates are properly formatted
        stock_data.set_index('Date', inplace=True)
        return stock_data

    except Exception as e:
        print(f"Error loading stock data: {str(e)}")
        raise


def download_stock_data(start_date, end_date):
    """Download stock data from Yahoo Finance"""
    try:
        # Download data from Yahoo Finance
        ticker = yf.Ticker("BBRI.JK")
        data = ticker.history(start=start_date, end=end_date)

        # Reset index to make Date a column and remove timezone info
        data = data.reset_index()
        data['Date'] = data['Date'].dt.tz_localize(None)

        # Rename columns to match existing format
        data = data.rename(columns={
            'Date': 'Date',
            'Open': 'Open',
            'High': 'High',
            'Low': 'Low',
            'Close': 'Close',
            'Volume': 'Volume'
        })

        # Select only needed columns
        data = data[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]

        return data

    except Exception as e:
        print(f"Error downloading stock data: {str(e)}")
        return pd.DataFrame()


def prepare_prediction_data(stock_data, days):
    """Prepare data for prediction"""
    scaler = MinMaxScaler()

    # Reshape data to 2D array
    close_values = stock_data['Close'].values.reshape(-1, 1)
    scaled_data = scaler.fit_transform(close_values)

    # Ensure we have enough data
    if len(scaled_data) < SEQUENCE_LENGTH:
        raise ValueError(
            f"Not enough data. Need at least {SEQUENCE_LENGTH} data points.")

    # Get the last SEQUENCE_LENGTH data points
    last_sequence = scaled_data[-SEQUENCE_LENGTH:]

    # Reshape to match the expected input shape (samples, time steps, features)
    X_predict = last_sequence.reshape(1, SEQUENCE_LENGTH, 1)

    return X_predict, scaler


def generate_predictions(model, X_predict, scaler, days):
    """Generate price predictions"""
    predictions = []
    current_batch = X_predict.copy()

    for _ in range(days):
        # Make prediction
        current_pred = model.predict(current_batch, verbose=0)
        predictions.append(current_pred[0, 0])

        # Update the sequence by removing the first element and adding the prediction
        current_batch = current_batch.reshape(SEQUENCE_LENGTH, 1)
        current_batch = np.vstack([current_batch[1:], current_pred])
        current_batch = current_batch.reshape(1, SEQUENCE_LENGTH, 1)

    # Convert predictions to price values
    predictions = np.array(predictions).reshape(-1, 1)
    predicted_prices = scaler.inverse_transform(predictions)

    return predicted_prices

# Flask routes


@app.route("/")
def index():
    return render_template("index.html", title="Beranda")


@app.route("/bbri")
def bbri():
    return render_template("bbri.html", title="BBRI")


@app.route("/lstm")
def lstm():
    return render_template("lstm.html", title="LSTM")


@app.route("/input")
def input():
    return render_template("input.html", title="Input")


@app.route("/hasil")
def hasil():
    try:
        # Load stock data
        stock_data = load_stock_data()

        # Generate Close Price History plot
        plt.figure(figsize=(15, 6))
        plt.plot(stock_data.index,
                 stock_data['Close'], color='blue', linewidth=2)
        plt.title('Historical Close Price BBRI')
        plt.xlabel('Date')
        plt.ylabel('Price (IDR)')
        plt.grid(True, alpha=0.3)

        # Save close price plot
        close_price_buffer = io.BytesIO()
        plt.savefig(close_price_buffer, format='png', bbox_inches='tight')
        close_price_buffer.seek(0)
        close_price_plot = base64.b64encode(
            close_price_buffer.getvalue()).decode()
        plt.close()

        # Calculate Moving Averages
        ma_100 = stock_data['Close'].rolling(window=100).mean()
        ma_365 = stock_data['Close'].rolling(window=365).mean()

        # Generate Moving Average plot
        plt.figure(figsize=(15, 6))
        plt.plot(stock_data.index, stock_data['Close'],
                 label='Close Price', color='blue', linewidth=2)
        plt.plot(stock_data.index, ma_100, label='MA-100',
                 color='green', linestyle='--', linewidth=2)
        plt.plot(stock_data.index, ma_365, label='MA-365',
                 color='red', linestyle='--', linewidth=2)
        plt.title('Close Price with Moving Averages')
        plt.xlabel('Date')
        plt.ylabel('Price (IDR)')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Save MA plot
        ma_buffer = io.BytesIO()
        plt.savefig(ma_buffer, format='png', bbox_inches='tight')
        ma_buffer.seek(0)
        ma_plot = base64.b64encode(ma_buffer.getvalue()).decode()
        plt.close()

        return render_template(
            "hasil.html",
            title="Hasil Analisis",
            close_price_plot=f"data:image/png;base64,{close_price_plot}",
            ma_plot=f"data:image/png;base64,{ma_plot}"
        )

    except Exception as e:
        print(f"Error generating plots: {str(e)}")
        return render_template(
            "hasil.html",
            title="Hasil Analisis",
            error="Terjadi kesalahan dalam menghasilkan visualisasi"
        )


@app.route("/predict", methods=["POST"])
def predict():
    """Handle prediction requests"""
    try:
        # Check if model is loaded
        if model is None:
            raise ValueError(
                "Model belum dimuat. Pastikan file model.keras tersedia dan valid.")

        # Get and validate inputs
        start_date = pd.to_datetime(request.form.get("start_date"))
        end_date = pd.to_datetime(request.form.get("end_date"))
        train_split = float(request.form.get("train_split", 80)) / 100
        days = int(request.form.get("days-predict", 0))

        if not all([start_date, end_date, train_split, days]):
            return render_template(
                "input.html",
                error="Semua parameter harus diisi",
                title="Input"
            )

        # Load and filter data
        stock_data = load_stock_data()

        # Convert index to datetime if it's not already
        if not isinstance(stock_data.index, pd.DatetimeIndex):
            stock_data.index = pd.to_datetime(stock_data.index)

        # Filter data between start and end dates
        mask = (stock_data.index >= start_date) & (
            stock_data.index <= end_date)
        filtered_data = stock_data[mask].copy()

        if len(filtered_data) < SEQUENCE_LENGTH:
            return render_template(
                "input.html",
                error=f"Data tidak cukup. Minimal {SEQUENCE_LENGTH} hari data diperlukan.",
                title="Input"
            )

        # Split data for training evaluation
        train_size = int(len(filtered_data) * train_split)
        train_data = filtered_data[:train_size]
        test_data = filtered_data[train_size:]

        # Prepare prediction data and generate predictions
        X_predict, scaler = prepare_prediction_data(filtered_data, days)
        predicted_prices = generate_predictions(model, X_predict, scaler, days)

        # Generate future dates
        last_date = filtered_data.index[-1]
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=days
        )

        # Format prediction data
        prediction_data = [
            {'date': date.strftime('%Y-%m-%d'), 'price': float(price[0])}
            for date, price in zip(future_dates, predicted_prices)
        ]

        # Calculate metrics and generate plots
        mape = calculate_mape(model, test_data)
        plots = {
            'trend': generate_trend_plot(filtered_data, future_dates, predicted_prices),
            'validation': generate_validation_plot(model, filtered_data)
        }

        # Generate AI recommendation
        ai_recommendation = analyze_prediction_trend(
            filtered_data, prediction_data, mape)

        return render_template(
            "prediksi.html",
            title="Hasil Prediksi",
            plots=plots,
            prediction_data=prediction_data,
            mape=mape,
            ai_recommendation=ai_recommendation,
            train_split=train_split * 100
        )

    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        return render_template(
            "error.html",
            error=f"Terjadi kesalahan: {str(e)}",
            title="Error"
        )


def generate_trend_plot(stock_data, future_dates, future_prices):
    """Generate historical and future trend plot"""
    plt.figure(figsize=(12, 6))

    # Plot historical data (last 100 days)
    historical_dates = stock_data.index[-100:]
    historical_prices = stock_data['Close'].iloc[-100:]
    plt.plot(historical_dates, historical_prices,
             color='blue', label='Data Historis')

    # Plot future predictions
    plt.plot(future_dates, future_prices,
             color='orange', label='Prediksi')

    plt.title('Trend Historis dan Prediksi Harga')
    plt.xlabel('Tanggal')
    plt.ylabel('Harga (IDR)')
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Convert plot to base64 string
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()

    return f'<img src="data:image/png;base64,{plot_url}">'


def generate_validation_plot(model, stock_data):
    """Generate validation plot comparing actual vs predicted values"""
    if len(stock_data) < SEQUENCE_LENGTH:
        return ""

    plt.figure(figsize=(12, 6))

    # Prepare data
    scaler = MinMaxScaler()
    close_values = stock_data['Close'].values.reshape(-1, 1)
    scaled_data = scaler.fit_transform(close_values)

    # Generate sequences
    X = []
    for i in range(len(scaled_data) - SEQUENCE_LENGTH):
        X.append(scaled_data[i:(i + SEQUENCE_LENGTH)])
    X = np.array(X)
    X = X.reshape(X.shape[0], SEQUENCE_LENGTH, 1)

    # Generate predictions
    predictions = model.predict(X, verbose=0)
    predictions = scaler.inverse_transform(predictions)

    # Prepare actual values for plotting
    actual_dates = stock_data.index[SEQUENCE_LENGTH:]
    actual_prices = stock_data['Close'].iloc[SEQUENCE_LENGTH:]

    # Plot
    plt.plot(actual_dates, actual_prices, label='Aktual', color='blue')
    plt.plot(actual_dates, predictions, label='Prediksi', color='orange')

    plt.title('Perbandingan Harga Aktual vs Prediksi')
    plt.xlabel('Tanggal')
    plt.ylabel('Harga (IDR)')
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Convert plot to base64
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()

    return f'<img src="data:image/png;base64,{plot_url}">'


def calculate_mape(model, stock_data):
    """Calculate Mean Absolute Percentage Error"""
    if len(stock_data) < SEQUENCE_LENGTH:
        return 0

    scaler = MinMaxScaler()
    close_values = stock_data['Close'].values.reshape(-1, 1)
    scaled_data = scaler.fit_transform(close_values)

    X, y = [], []
    for i in range(len(scaled_data) - SEQUENCE_LENGTH):
        sequence = scaled_data[i:(i + SEQUENCE_LENGTH)]
        target = scaled_data[i + SEQUENCE_LENGTH]
        X.append(sequence)
        y.append(target)

    X = np.array(X)
    X = X.reshape(X.shape[0], SEQUENCE_LENGTH, 1)
    y = np.array(y)

    predictions = model.predict(X, verbose=0)

    # Convert predictions back to original scale
    predictions_original = scaler.inverse_transform(predictions)
    y_original = scaler.inverse_transform(y)

    # Calculate MAPE
    mape = np.mean(
        np.abs((y_original - predictions_original) / y_original)) * 100
    return float(mape)


def analyze_prediction_trend(historical_data, prediction_data, mape):
    """Analyze prediction trend and generate AI recommendation"""

    # Get the last 5 historical prices and predicted prices
    last_actual = historical_data['Close'].iloc[-5:].values
    predicted_prices = [p['price'] for p in prediction_data[:5]]

    # Calculate trend percentages
    hist_trend = ((last_actual[-1] - last_actual[0]) / last_actual[0]) * 100
    pred_trend = (
        (predicted_prices[-1] - predicted_prices[0]) / predicted_prices[0]) * 100

    # Initialize recommendation
    recommendation = {
        'action': '',
        'confidence': '',
        'risk_level': '',
        'reasoning': []
    }

    # Determine action based on trends and MAPE
    if pred_trend > 2 and mape < 5:
        recommendation['action'] = 'BELI'
        confidence = 'TINGGI'
    elif pred_trend < -2 and mape < 5:
        recommendation['action'] = 'JUAL'
        confidence = 'TINGGI'
    elif abs(pred_trend) <= 2:
        recommendation['action'] = 'TAHAN'
        confidence = 'SEDANG'
    else:
        recommendation['action'] = 'TAHAN'
        confidence = 'RENDAH'

    # Determine risk level based on MAPE
    if mape < 3:
        risk_level = 'RENDAH'
    elif mape < 7:
        risk_level = 'SEDANG'
    else:
        risk_level = 'TINGGI'

    # Add reasoning
    recommendation['confidence'] = confidence
    recommendation['risk_level'] = risk_level

    # Generate reasoning based on analysis
    if recommendation['action'] == 'BELI':
        recommendation['reasoning'] = [
            f"Prediksi menunjukkan tren kenaikan {pred_trend:.1f}% dalam 5 hari ke depan",
            f"Tingkat akurasi model cukup baik dengan MAPE {mape:.2f}%",
            f"Tren historis menunjukkan pergerakan {hist_trend:.1f}% dalam 5 hari terakhir",
            "Momentum pasar positif berdasarkan analisis teknikal"
        ]
    elif recommendation['action'] == 'JUAL':
        recommendation['reasoning'] = [
            f"Prediksi menunjukkan tren penurunan {pred_trend:.1f}% dalam 5 hari ke depan",
            f"Tingkat akurasi model cukup baik dengan MAPE {mape:.2f}%",
            f"Tren historis menunjukkan pergerakan {hist_trend:.1f}% dalam 5 hari terakhir",
            "Indikasi teknikal menunjukkan momentum negatif"
        ]
    else:
        recommendation['reasoning'] = [
            f"Prediksi menunjukkan tren sideways {pred_trend:.1f}% dalam 5 hari ke depan",
            f"Tingkat akurasi model dengan MAPE {mape:.2f}%",
            f"Tren historis menunjukkan pergerakan {hist_trend:.1f}% dalam 5 hari terakhir",
            "Disarankan untuk menunggu sinyal yang lebih jelas"
        ]

    return recommendation


def generate_loss_plot(model_history):
    """Generate training/validation loss plot"""
    plt.figure(figsize=(12, 6))

    if not model_history or (len(model_history.get('loss', [])) == 0 and len(model_history.get('val_loss', [])) == 0):
        plt.text(0.5, 0.5, 'No training history available',
                 horizontalalignment='center',
                 verticalalignment='center',
                 transform=plt.gca().transAxes)
    else:
        epochs = range(1, len(model_history['loss']) + 1)
        plt.plot(epochs, model_history['loss'], 'b', label='Training Loss')
        if 'val_loss' in model_history:
            plt.plot(epochs, model_history['val_loss'],
                     'r', label='Validation Loss')

        plt.title('Model Loss During Training')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)

    plt.tight_layout()

    # Convert plot to base64
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()

    return f'<img src="data:image/png;base64,{plot_url}">'


if __name__ == "__main__":
    if model is None:
        print("Warning: Model failed to load. Predictions will not work.")
    if os.environ.get('FREEZER_BASE_URL'):
        freezer = Freezer(app)
        freezer.freeze()
    else:
        app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))

