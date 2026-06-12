import yfinance as yf

stock = yf.download("AAPL", start="2020-01-01", end="2025-01-01")

print(stock.head())