import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from prophet import Prophet

from statsmodels.tsa.arima.model import ARIMA

DATA_PATH = Path(r"C:\Users\vinay\OneDrive\Desktop\Project\Data\supermarket_sales.csv")

#loading data
df = pd.read_csv(DATA_PATH)

print("data is:",df )

df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)


print("Data loaded successfully")

print(df.shape)

print(df.head())

#data cleaning

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["time"] = pd.to_datetime(df["time"], format = "%H:%M" , errors ="coerce").dt.time
df["datetime"]= pd.to_datetime(df["date"].astype(str) + " "+df["time"].astype(str),errors="coerce")
df["revenue"] = df.get("total", df["unit_price"] * df["quantity"])
df["profit"] = df.get("gross_income", df["revenue"] * 0.05)
df["year"] = df["datetime"].dt.year
df["month"] = df["datetime"].dt.month
df["month_name"] = df["datetime"].dt.strftime("%b")
df["weekday"] = df["datetime"].dt.day_name()
df["hour"] = df["datetime"].dt.hour

print(df)

#KPI calculations

total_sales = df["revenue"].sum()
transactions = df["invoice_id"].nunique()
avg_basket = total_sales / transactions
units_per_transaction = df["quantity"].sum() / transactions

print("KPI calculations:","total_sales",total_sales,"transations:",transactions,"average basket sales",avg_basket,"units per transaction",units_per_transaction)


# Daily sales trend
daily_sales = df.groupby("date")["revenue"].sum()
plt.figure(figsize=(10, 5))
plt.plot(daily_sales.index, daily_sales.values, marker="o")
plt.title("Daily Sales Trend")
plt.xlabel("Date")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Sales by Branch
branch_sales = df.groupby("branch")["revenue"].sum().sort_values(ascending=False)
plt.figure(figsize=(6, 4))
branch_sales.plot(kind="bar", color="skyblue")
plt.title("Sales by Branch")
plt.ylabel("Revenue")
plt.show()

# Sales by Product Line
prod_sales = df.groupby("product_line")["revenue"].sum().sort_values(ascending=False)
plt.figure(figsize=(8, 4))
prod_sales.plot(kind="bar", color="coral")
plt.title("Sales by Product Line")
plt.ylabel("Revenue")
plt.xticks(rotation=45, ha="right")
plt.show()

# Hourly sales
hourly_sales = df.groupby("hour")["revenue"].sum()
plt.figure(figsize=(8, 4))
hourly_sales.plot(kind="bar", color="lightgreen")
plt.title("Hourly Sales")
plt.ylabel("Revenue")
plt.show()

# Sales by Weekday
weekday_sales = df.groupby("weekday")["revenue"].sum()
weekday_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
weekday_sales = weekday_sales.reindex(weekday_order)
plt.figure(figsize=(8, 4))
weekday_sales.plot(kind="bar", color="purple")
plt.title("Sales by Weekday")
plt.ylabel("Revenue")
plt.show()

# 5. Forecasting
# ==========================
print("\n=== Forecasting Next 30 Days ===")

daily = daily_sales.reset_index()
daily.columns = ["ds", "y"]

if Prophet:
    print("Using Prophet model...")
    model = Prophet()
    model.fit(daily)
    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)

    model.plot(forecast)
    plt.title("Sales Forecast (Prophet)")
    plt.show()
else:
    print("Prophet not installed. Using ARIMA model...")
    model = ARIMA(daily["y"], order=(5, 1, 0))
    fit = model.fit()
    forecast = fit.forecast(steps=30)

    plt.figure(figsize=(10, 5))
    plt.plot(daily["ds"], daily["y"], label="Historical")
    plt.plot(pd.date_range(daily["ds"].iloc[-1], periods=30, freq="D"), forecast, label="Forecast", color="red")
    plt.title("Sales Forecast (ARIMA)")
    plt.xlabel("Date")
    plt.ylabel("Revenue")
    plt.legend()
    plt.show()

print("✅ Forecasting complete")