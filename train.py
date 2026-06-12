# ==============================================================
# STOCK PRICE PREDICTION USING KAGGLE DATASET (BEGINNER FRIENDLY)
# ==============================================================
#
# Dataset folder structure:
# datasets/
# ├── aapl.us.txt
# ├── msft.us.txt
# ├── tsla.us.txt
# └── many other stock files...
#
# Each file contains columns:
# Date,Open,High,Low,Close,Volume,OpenInt
#
# This program:
# 1. Reads one stock file from datasets folder
# 2. Uses Open, High, Low, Close, Volume as features
# 3. Predicts next day's closing price
# 4. Evaluates the model
# 5. Shows graph
#
# ==============================================================
# INSTALL REQUIRED LIBRARIES
# ==============================================================
# pip install pandas numpy matplotlib scikit-learn
#
# ==============================================================
# CHANGE THIS FILE NAME TO ANY STOCK YOU WANT
# Examples:
#   aapl.us.txt  -> Apple
#   msft.us.txt  -> Microsoft
#   tsla.us.txt  -> Tesla
# ==============================================================
STOCK_FILE = r"D:\stock-price-predictor\Stocks\aapl.us.txt"

# ==============================================================
# IMPORT LIBRARIES
# ==============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==============================================================
# STEP 1: LOAD DATA
# ==============================================================
print("Loading dataset...")
df = pd.read_csv(STOCK_FILE)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumns in dataset:")
print(df.columns.tolist())

# ==============================================================
# STEP 2: KEEP REQUIRED COLUMNS
# ==============================================================
df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]

# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'])

# Remove missing values
df = df.dropna()

# Sort by date
df = df.sort_values('Date').reset_index(drop=True)

# ==============================================================
# STEP 3: CREATE TARGET COLUMN
# Target = Next day's Close price
# ==============================================================
df['Target'] = df['Close'].shift(-1)

# Remove last row because target is empty
df = df.dropna()

# ==============================================================
# STEP 4: CREATE FEATURES AND TARGET
# ==============================================================
X = df[['Open', 'High', 'Low', 'Close', 'Volume']]
y = df['Target']

# ==============================================================
# STEP 5: SPLIT DATA (80% Train, 20% Test)
# IMPORTANT: shuffle=False for time series data
# ==============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False
)

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))

# ==============================================================
# STEP 6: TRAIN MODEL
# ==============================================================
print("\nTraining model...")
model = LinearRegression()
model.fit(X_train, y_train)

print("Model training completed!")

# ==============================================================
# STEP 7: MAKE PREDICTIONS
# ==============================================================
y_pred = model.predict(X_test)

# ==============================================================
# STEP 8: EVALUATE MODEL
# ==============================================================
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n================ MODEL PERFORMANCE ================")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")
print("==================================================")

# ==============================================================
# STEP 9: PREDICT NEXT DAY CLOSING PRICE
# ==============================================================
latest_data = X.iloc[-1:].copy()
next_day_price = model.predict(latest_data)[0]

last_date = df['Date'].iloc[-1]
last_close = df['Close'].iloc[-1]

print("\n================ NEXT DAY PREDICTION ===============")
print(f"Last Date Available       : {last_date.date()}")
print(f"Last Closing Price        : {last_close:.2f}")
print(f"Predicted Next Day Close  : {next_day_price:.2f}")
print("===================================================")

# ==============================================================
# STEP 10: SAVE PREDICTIONS
# ==============================================================
results = pd.DataFrame({
    'Date': df['Date'].iloc[-len(y_test):].values,
    'Actual': y_test.values,
    'Predicted': y_pred
})

results.to_csv("predictions.csv", index=False)
print("\nPredictions saved to predictions.csv")

# ==============================================================
# STEP 11: PLOT ACTUAL VS PREDICTED
# ==============================================================
plt.figure(figsize=(14, 7))
plt.plot(results['Date'], results['Actual'], label='Actual Price')
plt.plot(results['Date'], results['Predicted'], label='Predicted Price')
plt.title('Stock Price Prediction')
plt.xlabel('Date')
plt.ylabel('Closing Price')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ==============================================================
# STEP 12: OPTIONAL - PLOT FULL CLOSING PRICE HISTORY
# ==============================================================
plt.figure(figsize=(14, 6))
plt.plot(df['Date'], df['Close'])
plt.title('Historical Closing Price')
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.grid(True)
plt.tight_layout()
plt.show()