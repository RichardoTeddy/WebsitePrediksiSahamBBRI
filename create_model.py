import pandas as pd
import numpy as np
# import matplotlib.pyplot as plt # Dihapus
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
import tensorflow as tf
from keras.callbacks import EarlyStopping
from keras.optimizers import Adam
import json
import yfinance as yf
import os
import random as python_random

# --- 0. Pengaturan Awal dan Konstanta ---
# Setel random seeds untuk reproduktifitas
np.random.seed(42)
python_random.seed(42)
tf.random.set_seed(42)


# Constants disamakan dengan notebook
DATA_PATH = 'BBRI.JK.NEW.csv'
SEQUENCE_LENGTH = 100
STEP = 5
TRAIN_SPLIT_RATIO = 0.9
VALIDATION_SPLIT_RATIO = 0.1
EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 0.001

# --- 1. Pengumpulan dan Persiapan Data ---
print("Tahap 1: Pengumpulan dan Persiapan Data")

# Load dataset
try:
    if not os.path.exists(DATA_PATH):
        print(
            f"File {DATA_PATH} tidak ditemukan. Mengunduh data histori saham...")
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365*22)

        ticker = yf.Ticker("BBRI.JK")
        stock_data_downloaded = ticker.history(start=start_date, end=end_date)
        stock_data_downloaded = stock_data_downloaded.reset_index()
        stock_data_downloaded = stock_data_downloaded[[
            'Date', 'Close', 'High', 'Low', 'Open', 'Volume']]
        stock_data_downloaded.to_csv(DATA_PATH, index=False)
        print(f"Data telah diunduh dan disimpan sebagai {DATA_PATH}")
        stock_data_df = stock_data_downloaded.copy()
    else:
        print(f"Memuat data dari {DATA_PATH}...")
        stock_data_df = pd.read_csv(DATA_PATH)
except Exception as e:
    print(f"Error saat memuat atau mengunduh data: {e}")
    exit()

print("Data awal dimuat:")
print(stock_data_df.head())
print(stock_data_df.tail())

print("\nMembersihkan data...")
if 'Date' not in stock_data_df.columns:
    print("Error: Kolom 'Date' tidak ditemukan dalam data.")
    exit()

stock_data_df['Date'] = pd.to_datetime(stock_data_df['Date'])
stock_data_df.set_index('Date', inplace=True)

initial_rows = len(stock_data_df)
stock_data_df = stock_data_df.drop_duplicates()
print(
    f"Jumlah baris setelah menghapus duplikat: {len(stock_data_df)} (dari {initial_rows})")

stock_data_df = stock_data_df.asfreq('B')
print(f"Jumlah baris setelah asfreq('B'): {len(stock_data_df)}")

stock_data_df.interpolate(method='linear', inplace=True)
print("Nilai kosong setelah interpolasi:")
print(stock_data_df.isnull().sum())

closing_price_df = stock_data_df[['Close']].copy()

# --- 2. Preprocessing Data untuk LSTM ---
print("\nTahap 2: Preprocessing Data untuk LSTM")

scaler = MinMaxScaler(feature_range=(0, 1))
closing_price_df.dropna(inplace=True)
scaled_data = scaler.fit_transform(closing_price_df[['Close']])
print(f"Jumlah data setelah scaling dan dropna: {len(scaled_data)}")

if len(scaled_data) < SEQUENCE_LENGTH + STEP:
    print(
        f"Error: Data tidak cukup setelah preprocessing ({len(scaled_data)} baris) untuk membuat sequence dengan panjang {SEQUENCE_LENGTH}.")
    exit()

# Bagian visualisasi tren harga penutupan DIHAPUS
# Bagian visualisasi perbandingan harga asli dan ternormalisasi DIHAPUS
# Bagian pembuatan fitur moving average dan plotnya DIHAPUS

# Pembuatan Urutan (Sequences)
print("\nMembuat urutan data...")
x_data = []
y_data = []

for i in range(SEQUENCE_LENGTH, len(scaled_data), STEP):
    sequence = scaled_data[i-SEQUENCE_LENGTH:i]
    target = scaled_data[i]
    x_data.append(sequence)
    y_data.append(target)

x_data = np.array(x_data)
y_data = np.array(y_data)

if len(x_data) == 0:
    print("Error: Tidak ada data urutan yang berhasil dibuat. Cek panjang scaled_data dan parameter SEQUENCE_LENGTH/STEP.")
    exit()

print(f"Bentuk x_data: {x_data.shape}, Bentuk y_data: {y_data.shape}")

# Pembagian Data
print("Membagi data menjadi set pelatihan, validasi, dan pengujian...")
train_samples_count = int(len(x_data) * TRAIN_SPLIT_RATIO)
x_train_full, y_train_full = x_data[:
                                    train_samples_count], y_data[:train_samples_count]
x_test, y_test = x_data[train_samples_count:], y_data[train_samples_count:]

val_samples_count = int(len(x_train_full) * VALIDATION_SPLIT_RATIO)
x_val, y_val = x_train_full[-val_samples_count:], y_train_full[-val_samples_count:]
x_train, y_train = x_train_full[:-
                                val_samples_count], y_train_full[:-val_samples_count]

print(f"Data shapes:")
print(f"x_train: {x_train.shape}, y_train: {y_train.shape}")
print(f"x_val: {x_val.shape}, y_val: {y_val.shape}")
print(f"x_test: {x_test.shape}, y_test: {y_test.shape}")

# Bagian visualisasi distribusi data DIHAPUS

# --- 3. Pembuatan Model LSTM ---
print("\nTahap 3: Pembuatan Model LSTM")
model = Sequential([
    LSTM(256, return_sequences=True, input_shape=(x_train.shape[1], 1)),
    Dropout(0.2),
    LSTM(128),
    Dropout(0.2),
    Dense(1)
])

model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
              loss='mean_squared_error')

model.summary()

# --- 4. Pelatihan Model ---
print("\nTahap 4: Pelatihan Model")
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

history = model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping],
    verbose=1
)

print("Menyimpan histori model...")
history_dict_float = {k: [float(val) for val in v]
                      for k, v in history.history.items()}
with open('model_history.json', 'w') as f:
    json.dump(history_dict_float, f)

# Bagian visualisasi training loss vs validation loss DIHAPUS

# --- 5. Evaluasi Model ---
print("\nTahap 5: Evaluasi Model")
predictions_scaled = model.predict(x_test)
inv_predictions = scaler.inverse_transform(predictions_scaled)
inv_y_test = scaler.inverse_transform(y_test)

mape = np.mean(np.abs((inv_y_test - inv_predictions) / inv_y_test)) * 100
accuracy = 100 - mape

print("\nPerforma Model:")
print(f'MAPE: {mape:.4f}%')
print(f'Akurasi: {accuracy:.2f}%')

# Bagian visualisasi prediksi vs aktual DIHAPUS
# Bagian visualisasi MAPE dan Akurasi DIHAPUS

# --- 6. Prediksi Masa Depan ---
print("\nTahap 6: Prediksi 10 Hari ke Depan")
last_sequence_scaled = scaled_data[-SEQUENCE_LENGTH:].reshape(
    1, SEQUENCE_LENGTH, 1)
future_predictions_scaled = []
current_sequence = last_sequence_scaled.copy()

for _ in range(10):
    next_day_prediction_scaled = model.predict(current_sequence, verbose=0)
    future_predictions_scaled.append(next_day_prediction_scaled[0, 0])
    new_entry_scaled = next_day_prediction_scaled.reshape(1, 1, 1)
    current_sequence = np.append(
        current_sequence[:, 1:, :], new_entry_scaled, axis=1)

future_predictions_inv = scaler.inverse_transform(
    np.array(future_predictions_scaled).reshape(-1, 1)).flatten()
for i, pred_price in enumerate(future_predictions_inv):
    print(f"Hari ke-{i+1}: {pred_price:.2f}")

# Bagian visualisasi prediksi masa depan DIHAPUS

# --- 7. Simpan Model (jika perlu) ---
print("\nMenyimpan model terlatih...")
model.save('model.keras')
print("Model telah disimpan sebagai model.keras")

print("\n--- Skrip Selesai ---")

if __name__ == "__main__":
    pass
