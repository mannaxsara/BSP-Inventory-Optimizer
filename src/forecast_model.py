"""
BSP Raw Material Inventory & Demand Forecasting Engine
--------------------------------------------------------
Reads BSP_Inventory_Data.xlsx, trains a Prophet time-series model PER MATERIAL.
Supports Incremental Training (warm start).
Computes MA7/MA14 and Department breakdowns.
"""

import json
import logging
import warnings
import os
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
from prophet import Prophet
from prophet.serialize import model_to_json, model_from_json

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_RAW_DIR = os.path.join(SCRIPT_DIR, "..", "data", "raw")
DATA_PROCESSED_DIR = os.path.join(SCRIPT_DIR, "..", "data", "processed")
SOURCE_FILE = os.path.join(DATA_RAW_DIR, "BSP_Inventory_Data.xlsx")
TODAY = pd.Timestamp("2026-06-19")
FORECAST_HORIZON_DAYS = 60
SAFETY_BUFFER_DAYS = 5
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")
LOG_FILE = os.path.join(MODELS_DIR, "training_log.json")

parser = argparse.ArgumentParser()
parser.add_argument("--scratch", action="store_true", help="Retrain from scratch")
parser.add_argument("--continue", dest="continue_mode", action="store_true", help="Warm start from saved models")
args, unknown = parser.parse_known_args()

MODE = "scratch" if args.scratch else "continue" if args.continue_mode else "auto"

os.makedirs(MODELS_DIR, exist_ok=True)
if MODE == 'scratch':
    for fname in os.listdir(MODELS_DIR):
        if fname.endswith('.json') and fname != "training_log.json":
            os.remove(os.path.join(MODELS_DIR, fname))

train_log = {}
if os.path.exists(LOG_FILE):
    with open(LOG_FILE) as f:
        train_log = json.load(f)

if MODE == 'auto':
    has_models = any(f.endswith('.json') for f in os.listdir(MODELS_DIR) if f != "training_log.json")
    actual_mode = 'continue' if has_models else 'scratch'
else:
    actual_mode = MODE

print(f"Starting forecasting in {actual_mode.upper()} mode ...")

print("Loading dataset ...")
df = pd.read_excel(SOURCE_FILE, parse_dates=["Date"])
df = df.sort_values(["Material_ID", "Date"]).reset_index(drop=True)

materials = df[["Material_ID", "Material_Name", "Category"]].drop_duplicates()
print(f"Loaded {len(df):,} rows across {len(materials)} materials "
      f"({df['Date'].min().date()} -> {df['Date'].max().date()})")

forecast_rows = []
material_summary = []

for mat_id, mat_df in df.groupby("Material_ID", sort=False):
    mat_name = mat_df["Material_Name"].iloc[0]
    category = mat_df["Category"].iloc[0]

    mat_df = mat_df.sort_values("Date")
    mat_df['MA7'] = mat_df['Issued_Qty'].rolling(7).mean()
    mat_df['MA14'] = mat_df['Issued_Qty'].rolling(14).mean()

    history = mat_df[mat_df["Date"] <= TODAY].copy()
    future_actual = mat_df[mat_df["Date"] > TODAY].copy()

    train = history[["Date", "Issued_Qty"]].rename(columns={"Date": "ds", "Issued_Qty": "y"})

    model_path = os.path.join(MODELS_DIR, f"{str(mat_id).replace(' ', '_')}.json")
    last_trained_date = train_log.get(str(mat_id), {}).get('last_date', None)

    if actual_mode == 'continue' and os.path.exists(model_path) and last_trained_date:
        new_rows = train[train['ds'] > pd.to_datetime(last_trained_date)]
        if len(new_rows) == 0:
            with open(model_path) as f:
                model = model_from_json(f.read())
        else:
            with open(model_path) as f:
                saved_model = model_from_json(f.read())
            model = Prophet(
                daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True,
                seasonality_mode="multiplicative", interval_width=0.95, 
                changepoint_prior_scale=0.8, seasonality_prior_scale=25.0
            )
            model.fit(train, init=saved_model.params)
    else:
        model = Prophet(
            daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True,
            seasonality_mode="multiplicative", interval_width=0.95, 
            changepoint_prior_scale=0.8, seasonality_prior_scale=25.0
        )
        model.fit(train)

    with open(model_path, 'w') as f:
        f.write(model_to_json(model))
    
    train_log[str(mat_id)] = {
        'last_date': str(train['ds'].max().date()),
        'total_rows': len(train),
        'last_trained_on': datetime.now().strftime("%Y-%m-%d %H:%M"),
        'mode': actual_mode,
    }

    future = model.make_future_dataframe(periods=FORECAST_HORIZON_DAYS)
    fc = model.predict(future)
    fc["yhat"] = fc["yhat"].clip(lower=0)
    fc["yhat_lower"] = fc["yhat_lower"].clip(lower=0)
    fc["yhat_upper"] = fc["yhat_upper"].clip(lower=0)

    fc_hist = fc[fc["ds"] <= TODAY]
    fc_future = fc[fc["ds"] > TODAY]

    hist_tail = history.tail(365)[["Date", "Issued_Qty", "Closing_Stock", "Reorder_Level", "MA7", "MA14"]]
    fc_hist_tail = fc_hist.tail(365)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
    merged_hist = hist_tail.merge(fc_hist_tail, left_on="Date", right_on="ds", how="left")

    for _, r in merged_hist.iterrows():
        forecast_rows.append({
            "Material_ID": mat_id, "Material_Name": mat_name, "Category": category,
            "Date": r["Date"].strftime("%Y-%m-%d"),
            "Actual_Issued": round(float(r["Issued_Qty"]), 1),
            "Predicted_Issued": round(float(r["yhat"]), 1) if pd.notna(r["yhat"]) else None,
            "Lower": round(float(r["yhat_lower"]), 1) if pd.notna(r["yhat_lower"]) else None,
            "Upper": round(float(r["yhat_upper"]), 1) if pd.notna(r["yhat_upper"]) else None,
            "MA7": round(float(r["MA7"]), 1) if pd.notna(r["MA7"]) else None,
            "MA14": round(float(r["MA14"]), 1) if pd.notna(r["MA14"]) else None,
            "Type": "history",
        })

    future_join = fc_future[["ds", "yhat", "yhat_lower", "yhat_upper"]].merge(
        future_actual[["Date", "Issued_Qty"]], left_on="ds", right_on="Date", how="left"
    )
    for _, r in future_join.iterrows():
        forecast_rows.append({
            "Material_ID": mat_id, "Material_Name": mat_name, "Category": category,
            "Date": r["ds"].strftime("%Y-%m-%d"),
            "Actual_Issued": round(float(r["Issued_Qty"]), 1) if pd.notna(r["Issued_Qty"]) else None,
            "Predicted_Issued": round(float(r["yhat"]), 1),
            "Lower": round(float(r["yhat_lower"]), 1),
            "Upper": round(float(r["yhat_upper"]), 1),
            "MA7": None, "MA14": None,
            "Type": "forecast",
        })

    valid = future_join.dropna(subset=["Issued_Qty"])
    valid = valid[valid["Issued_Qty"] > 0]
    mape = float(np.mean(np.abs((valid["Issued_Qty"] - valid["yhat"]) / valid["Issued_Qty"])) * 100) if len(valid) else None

    latest = history.iloc[-1]
    current_stock = float(latest["Closing_Stock"])
    reorder_level = float(latest["Reorder_Level"])
    lead_time = float(latest["Lead_Time_Days"])
    unit_cost = float(latest["Unit_Cost"])
    vendor_rating = float(latest["Vendor_Rating"])
    supplier = latest["Supplier"]
    department = latest["Department"]
    warehouse = latest["Warehouse"]

    avg_daily_demand = float(fc_future["yhat"].mean())
    next7_demand = float(fc_future.head(7)["yhat"].sum())
    next30_demand = float(fc_future.head(30)["yhat"].sum())

    days_of_stock = current_stock / avg_daily_demand if avg_daily_demand > 0 else 999
    running_stock = current_stock
    shortage_date = None
    for _, r in fc_future.iterrows():
        running_stock -= r["yhat"]
        if running_stock <= 0 and shortage_date is None:
            shortage_date = r["ds"].strftime("%Y-%m-%d")
            break

    cover_needed_days = lead_time + SAFETY_BUFFER_DAYS
    stock_at_lead_time = current_stock - (avg_daily_demand * lead_time)
    reorder_now = (current_stock <= reorder_level) or (days_of_stock <= cover_needed_days)

    suggested_order_qty = max(0.0, round((avg_daily_demand * (lead_time + 30)) - current_stock, 0))

    if current_stock <= 0:
        risk = "Critical - Out of Stock"
    elif reorder_now:
        risk = "High - Reorder Now"
    elif days_of_stock <= cover_needed_days + 7:
        risk = "Medium - Monitor"
    else:
        risk = "Low - Healthy"

    material_summary.append({
        "Material_ID": mat_id,
        "Material_Name": mat_name,
        "Category": category,
        "Department": department,
        "Supplier": supplier,
        "Warehouse": warehouse,
        "Current_Stock": round(current_stock, 0),
        "Reorder_Level": round(reorder_level, 0),
        "Unit_Cost": round(unit_cost, 0),
        "Inventory_Value": round(current_stock * unit_cost, 0),
        "Lead_Time_Days": round(lead_time, 0),
        "Vendor_Rating": round(vendor_rating, 1),
        "Avg_Daily_Demand_Forecast": round(avg_daily_demand, 2),
        "Next7Day_Demand_Forecast": round(next7_demand, 0),
        "Next30Day_Demand_Forecast": round(next30_demand, 0),
        "Days_Of_Stock_Remaining": round(days_of_stock, 1),
        "Projected_Shortage_Date": shortage_date,
        "Reorder_Now": bool(reorder_now),
        "Suggested_Order_Qty": suggested_order_qty,
        "Risk_Level": risk,
        "Forecast_MAPE_Pct": round(mape, 1) if mape is not None else None,
        "Last_Trained_On": train_log[str(mat_id)]['last_trained_on'],
    })

    print(f"  [{mat_id}] {mat_name:<20} | stock={current_stock:>6.0f} | risk={risk}")

with open(LOG_FILE, 'w') as f:
    json.dump(train_log, f, indent=2)

hist_all = df[(df["Date"] <= TODAY + pd.Timedelta(days=60)) & (df["Date"] >= TODAY - pd.Timedelta(days=180))]
daily_trend = hist_all.groupby("Date").agg(
    Total_Issued=("Issued_Qty", "sum"),
    Total_Received=("Received_Qty", "sum"),
    Total_Closing_Value=("Closing_Stock", "sum"),
).reset_index()

pred_agg = {}
for r in forecast_rows:
    d = r["Date"]
    if r["Predicted_Issued"] is not None:
        pred_agg[d] = pred_agg.get(d, 0) + r["Predicted_Issued"]

daily_trend_records = []
for _, r in daily_trend.iterrows():
    d_str = r["Date"].strftime("%Y-%m-%d")
    daily_trend_records.append({
        "Date": d_str,
        "Total_Issued": float(r["Total_Issued"]),
        "Total_Received": float(r["Total_Received"]),
        "Total_Closing_Value": float(r["Total_Closing_Value"]),
        "Total_Predicted": float(pred_agg.get(d_str, 0))
    })

monthly = hist_all.copy()
monthly["Month"] = monthly["Date"].dt.to_period("M").astype(str)
monthly_trend = monthly.groupby("Month").agg(
    Total_Issued=("Issued_Qty", "sum"),
    Total_Received=("Received_Qty", "sum"),
).reset_index()

pred_monthly_agg = {}
for r in forecast_rows:
    m_str = r["Date"][:7]
    if r["Predicted_Issued"] is not None:
        pred_monthly_agg[m_str] = pred_monthly_agg.get(m_str, 0) + r["Predicted_Issued"]

monthly_trend_records = []
for _, r in monthly_trend.iterrows():
    m_str = r["Month"]
    monthly_trend_records.append({
        "Month": m_str,
        "Total_Issued": float(r["Total_Issued"]),
        "Total_Received": float(r["Total_Received"]),
        "Total_Predicted": float(pred_monthly_agg.get(m_str, 0))
    })

summary_df = pd.DataFrame(material_summary)
category_breakdown = summary_df.groupby("Category").agg(
    Material_Count=("Material_ID", "count"),
    Total_Stock=("Current_Stock", "sum"),
    Total_Value=("Inventory_Value", "sum"),
    Avg_Days_Of_Stock=("Days_Of_Stock_Remaining", "mean"),
).reset_index().round(1).to_dict(orient="records")

department_breakdown = df[df["Date"] <= TODAY].groupby("Department").agg(
    Total_Issued=("Issued_Qty", "sum")
).reset_index().to_dict(orient="records")

total_inventory_value = float(summary_df["Inventory_Value"].sum())
total_materials = len(summary_df)
critical_count = int((summary_df["Risk_Level"] == "Critical - Out of Stock").sum())
reorder_count = int(summary_df["Reorder_Now"].sum())
healthy_count = int((summary_df["Risk_Level"] == "Low - Healthy").sum())
avg_lead_time = float(summary_df["Lead_Time_Days"].mean())
avg_vendor_rating = float(summary_df["Vendor_Rating"].mean())
overall_mape = float(summary_df["Forecast_MAPE_Pct"].dropna().mean())

kpis = {
    "total_materials": total_materials,
    "total_inventory_value": round(total_inventory_value, 0),
    "critical_stockouts": critical_count,
    "materials_needing_reorder": reorder_count,
    "healthy_materials": healthy_count,
    "avg_lead_time_days": round(avg_lead_time, 1),
    "avg_vendor_rating": round(avg_vendor_rating, 2),
    "model_avg_mape_pct": round(overall_mape, 1),
    "as_of_date": TODAY.strftime("%Y-%m-%d"),
    "forecast_horizon_days": FORECAST_HORIZON_DAYS,
    "training_mode": actual_mode,
}

os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
forecast_df = pd.DataFrame(forecast_rows)
forecast_df.to_csv(os.path.join(DATA_PROCESSED_DIR, "forecast_results.csv"), index=False)

dashboard_data = {
    "kpis": kpis,
    "materials": material_summary,
    "category_breakdown": category_breakdown,
    "department_breakdown": department_breakdown,
    "daily_trend": daily_trend_records,
    "monthly_trend": monthly_trend_records,
}
with open(os.path.join(DATA_PROCESSED_DIR, "dashboard_data.json"), "w") as f:
    json.dump(dashboard_data, f, indent=2, default=str)

forecast_by_material = {}
for mat_id, g in forecast_df.groupby("Material_ID"):
    forecast_by_material[mat_id] = g.drop(columns=["Material_ID"]).to_dict(orient="records")
with open(os.path.join(DATA_PROCESSED_DIR, "forecast_by_material.json"), "w") as f:
    json.dump(forecast_by_material, f, default=str)

print("Saved output files.")
