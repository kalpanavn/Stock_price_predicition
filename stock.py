import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Dense, Dropout, LSTM, LayerNormalization, 
    MultiHeadAttention, GlobalAveragePooling1D, Concatenate
)
from tensorflow.keras.models import Model
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ============================================================
# STEP 1: DOWNLOAD STOCK DATA
# ============================================================
print("--- Step 1: Downloading Stock Data ---")
stock_symbol = 'AAPL'
# Fetching up to recent data
stock_data = yf.download(stock_symbol, start='2020-01-01', end='2026-01-01')
print(stock_data.head())

# Extract close price
close_data = stock_data[['Close']].values

# ============================================================
# STEP 2: SIMULATE/ALIGN DAILY SENTIMENT SCORES
# ============================================================
print("\n--- Step 2: Processing Daily Sentiment Data ---")
# Generates a continuous daily sentiment metric matching the stock timeline
# In production, replace this with your daily scraped news sentiment averages (-1.0 to 1.0)
num_days = len(close_data)
simulated_sentiment = np.random.uniform(-0.8, 0.8, size=(num_days, 1))

# ============================================================
# STEP 3: NORMALIZE DATA
# ============================================================
print("\n--- Step 3: Scaling Features ---")
scaler_price = MinMaxScaler(feature_range=(0, 1))
scaled_prices = scaler_price.fit_transform(close_data)

# Sentiment is already bound, but scaling keeps neural nets stable
scaler_sentiment = MinMaxScaler(feature_range=(0, 1))
scaled_sentiment = scaler_sentiment.fit_transform(simulated_sentiment)

# ============================================================
# STEP 4: CREATE SEQUENCES FOR MULTI-INPUT MODEL
# ============================================================
print("\n--- Step 4: Generating Time-Series Sequences ---")
sequence_length = 60

X_price, X_sentiment, y = [], [], []

for i in range(sequence_length, num_days):
    # Historical window for prices
    X_price.append(scaled_prices[i-sequence_length:i])
    # The sentiment registered on the target day 'i' we want to predict
    X_sentiment.append(scaled_sentiment[i])
    # Target price
    y.append(scaled_prices[i])

X_price = np.array(X_price)
X_sentiment = np.array(X_sentiment)
y = np.array(y)

print(u"Price Sequence Shape: ", X_price.shape)
print(u"Target Sentiment Shape:", X_sentiment.shape)
print(u"Target Price Shape:    ", y.shape)

# ============================================================
# STEP 5: TRAIN-TEST SPLIT
# ============================================================
train_size = int(len(X_price) * 0.8)

X_price_train, X_price_test = X_price[:train_size], X_price[train_size:]
X_sent_train, X_sent_test = X_sentiment[:train_size], X_sentiment[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# ============================================================
# STEP 6: DEFINE TRANSFORMER ENCODER LAYER
# ============================================================
class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super(TransformerBlock, self).__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate
        
        self.att = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential([
            Dense(ff_dim, activation='relu'),
            Dense(embed_dim)
        ])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(rate)
        self.dropout2 = Dropout(rate)

    def call(self, inputs, training=False):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

    def get_config(self):
        config = super(TransformerBlock, self).get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "rate": self.rate,
        })
        return config

# ============================================================
# STEP 7: BUILD THE MULTI-INPUT HYBRID ARCHITECTURE
# ============================================================
print("\n--- Step 7: Constructing Functional Functional API Model ---")

# Branch A: Time-Series Price Data (LSTM + Transformer)
price_input = Input(shape=(X_price.shape[1], X_price.shape[2]), name="Price_Sequence_Input")
lstm_out = LSTM(64, return_sequences=True)(price_input)
lstm_out = Dropout(0.2)(lstm_out)

transformer_out = TransformerBlock(embed_dim=64, num_heads=4, ff_dim=128)(lstm_out)
pooling_out = GlobalAveragePooling1D()(transformer_out)
price_branch = Dense(32, activation='relu')(pooling_out)

# Branch B: Text Sentiment Feature Data
sentiment_input = Input(shape=(X_sentiment.shape[1],), name="Sentiment_Input")
sentiment_branch = Dense(16, activation='relu')(sentiment_input)

# Merge Branches together
merged = Concatenate()([price_branch, sentiment_branch])

# Deep layers post-fusion
x = Dense(32, activation='relu')(merged)
x = Dropout(0.2)(x)
output_layer = Dense(1, name="Target_Prediction")(x)

# Define full Multi-Input Model
model = Model(inputs=[price_input, sentiment_input], outputs=output_layer)

model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])
model.summary()

# ============================================================
# STEP 8: TRAIN MODEL WITH VALIDATION
# ============================================================
print("\n--- Step 8: Training Model ---")
history = model.fit(
    x=[X_price_train, X_sent_train],
    y=y_train,
    epochs=25,
    batch_size=32,
    validation_data=([X_price_test, X_sent_test], y_test),
    verbose=1
)

# STEP 9: MAKE PREDICTIONS & INVERSE TRANSFORM
# ============================================================
print("\n--- Step 9: Running Predictions & Evaluation ---")
predictions_scaled = model.predict([X_price_test, X_sent_test])

# Scale metrics back to real dollars
predictions = scaler_price.inverse_transform(predictions_scaled)
y_test_actual = scaler_price.inverse_transform(y_test)

# Evaluation metrics
mse = mean_squared_error(y_test_actual, predictions)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test_actual, predictions)

print("\n============================")
print("     MODEL PERFORMANCE")
print("============================")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}\n")

# ============================================================
# STEP 10: RE-ENGINEERED PLOT & GRAPH VISUALIZATION
# ============================================================
plt.figure(figsize=(15, 7))
plt.plot(y_test_actual, label='Actual AAPL Price', color='#2ca02c', linewidth=2)
plt.plot(predictions, label='Hybrid Model Prediction', color='#ff7f0e', linestyle='--', linewidth=2)

plt.title('Apple Inc. (AAPL) Price Prediction — LSTM + Transformer with Sentiment Fusion', fontsize=14, fontweight='bold')
plt.xlabel('Trading Days (Test Split Partition)', fontsize=12)
plt.ylabel('Stock Value ($ USD)', fontsize=12)
plt.legend(loc='upper left', fontsize=11)
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.show()

# ============================================================
# STEP 11: FUTURE TARGET PREDICTION (TOMORROW)
# ============================================================
print("\n--- Step 11: Simulating Next-Day Outlook ---")
last_60_days_prices = scaled_prices[-60:]
last_60_days_prices = np.expand_dims(last_60_days_prices, axis=0)

# Provide tomorrow's expected sentiment score context (e.g., highly positive news = 0.75)
tomorrow_sentiment_score = np.array([[0.75]]) 
tomorrow_sentiment_scaled = scaler_sentiment.transform(tomorrow_sentiment_score)

next_day_prediction_scaled = model.predict([last_60_days_prices, tomorrow_sentiment_scaled])
next_day_prediction = scaler_price.inverse_transform(next_day_prediction_scaled)

print(f"\nPredicted Price for next trading session: ${next_day_prediction[0][0]:.2f}")
