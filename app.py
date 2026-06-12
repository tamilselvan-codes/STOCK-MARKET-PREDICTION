from flask import Flask, render_template, request, jsonify
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

app = Flask(__name__)

STOCK_FOLDER = r"D:\stock-price-predictor\Stocks"


def predict_stock(stock_file):
    file_path = os.path.join(STOCK_FOLDER, stock_file)

    if not os.path.exists(file_path):
        return {"error": "Stock file not found."}

    df = pd.read_csv(file_path)
    df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.dropna().sort_values('Date').reset_index(drop=True)

    df['Target'] = df['Close'].shift(-1)
    df = df.dropna()

    X = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    y = df['Target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    latest_data = X.iloc[-1:]
    predicted_price = model.predict(latest_data)[0]

    return {
        "stock_file": stock_file,
        "last_close": float(df['Close'].iloc[-1]),
        "predicted_price": float(predicted_price),
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
    }


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    stock_file = data.get('stock_file', '').strip()

    if not stock_file:
        return jsonify({"error": "Please enter a stock file name."}), 400

    result = predict_stock(stock_file)

    if 'error' in result:
        return jsonify(result), 400

    return jsonify(result)


if __name__ == '__main__':
    app.run(debug=True)