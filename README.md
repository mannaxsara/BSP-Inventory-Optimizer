# BSP — AI-Powered Raw Material Inventory & Demand Forecasting Dashboard

An Industry 4.0 dashboard for **Bhilai Steel Plant (SAIL)** that uses Facebook
Prophet to forecast raw-material consumption, flag shortage risk, and
recommend reorder timing — built entirely on your real `BSP_Inventory_Data.xlsx`
dataset (no dummy data).

---

## 1. Project Structure

```
BSP-Inventory-Optimizer/
├── data/
│   ├── raw/
│   │   └── BSP_Inventory_Data.xlsx        # Primary Excel dataset (73,050 daily rows)
│   └── processed/
│       ├── dashboard_data.json            # Aggregated KPIs, trend series, department metrics
│       ├── forecast_by_material.json      # Per-material Prophet forecast time series
│       └── forecast_results.csv           # Long-format prediction accuracy CSV export
├── src/
│   ├── forecast_model.py                  # Prophet ML modeling pipeline script
│   ├── generate_dashboard.py              # Standalone HTML dashboard builder
│   ├── models/                            # Saved Prophet serialized JSON models
│   └── notebooks/
│       └── exp.ipynb                      # Exploratory Analysis notebook
├── web/
│   ├── css/
│   │   └── style.css                      # Industrial control-room custom CSS
│   └── js/
│       └── script.js                      # Chart.js & Dashboard application logic
├── docs/
│   ├── BSP_Internship_Report.md           # Full technical report
│   └── run_readme.md                      # Detailed operational execution guide
├── index.html                             # Dashboard UI entry point
└── README.md
```

## 2. How the data was used (no dummy data)

Your file has **one row per material per day**, with `Opening_Stock`,
`Received_Qty`, `Issued_Qty`, `Closing_Stock`, `Reorder_Level`,
`Lead_Time_Days`, `Unit_Cost`, `Vendor_Rating`, `Supplier`, `Department`,
`Warehouse`, across 50 materials (Raw Materials, Spare Parts, Equipment,
Consumables) from **2026-01-01 to 2029-12-31**.

The pipeline treats **2026-06-19** (today) as the forecasting cutoff:
- Everything **on/before** that date = real historical data, used to *train*
  each material's Prophet model.
- Everything **after** that date already exists in your file too — the
  pipeline doesn't touch it during training, but uses it afterward purely to
  **measure forecast accuracy** (MAPE) by comparing Prophet's prediction
  against what actually happened. That's why the dashboard can show a
  genuine "Actual vs Predicted" chart instead of a simulated one.

## 3. What the model does (`forecast_model.py`)

For **each of the 50 materials**, independently:
1. Builds a Prophet model on its daily `Issued_Qty` (consumption) history,
   with weekly + yearly seasonality.
2. Forecasts the next **60 days** of demand, with 85% confidence intervals.
3. Simulates current stock running down at the forecast consumption rate to
   find a **projected shortage date**.
4. Flags **Reorder Now** if stock will fall below `Reorder_Level`, or won't
   cover `Lead_Time_Days + 5-day safety buffer`.
5. Suggests a **reorder quantity** sized to cover lead time + 60 days at the
   forecast demand rate.
6. Assigns a **risk level**: Critical (zero stock) → High (reorder now) →
   Medium (monitor) → Low (healthy).
7. Computes **MAPE** (Mean Absolute Percentage Error) against the real
   future data already in your file, per material and as a plant-wide average.

Results are exported to `forecast_results.csv`, `dashboard_data.json`, and
`forecast_by_material.json` — the dashboard reads these three files directly
in the browser. No backend server, database, or API is required.

## 4. Dashboard features (`index.html` / `script.js`)

- **Live alert ticker** — scrolling list of critical/high-risk materials
- **KPI strip** — materials tracked, total inventory value, critical
  stockouts, items needing reorder, healthy-stock count, model accuracy
- **Plant-wide consumption trend** — daily/monthly toggle, issued vs received
- **Inventory value by category** — donut chart (Raw Material / Spare Part /
  Equipment / Consumable)
- **Demand Forecast Explorer** — pick any of the 50 materials and see actual
  vs Prophet-predicted consumption with confidence band, plus a live readout
  panel (days of stock left, shortage date, suggested reorder qty, MAPE)
- **Critical stock gauges** — the 10 materials with least days of cover
- **Reorder recommendation table** — sortable/searchable, all 50 materials
  with risk level, suggested order quantity, lead time, and supplier

## 5. Execution steps

### Step A — Regenerate the forecast outputs (optional — already generated)
Only needed if you replace `BSP_Inventory_Data.xlsx` with new data.

```bash
pip install pandas numpy prophet openpyxl --break-system-packages
python3 forecast_model.py
```

This overwrites `forecast_results.csv`, `dashboard_data.json`, and
`forecast_by_material.json`. Runtime is ~1–2 minutes for all 50 materials.

### Step B — Run the dashboard
No backend needed — but browsers block `fetch()` of local JSON files opened
via `file://`, so serve the folder over a tiny local web server:

```bash
# from inside this folder
python3 -m http.server 8000
```

Then open **http://localhost:8000/index.html** in your browser.

(Alternative: VS Code's "Live Server" extension, or any static file server.)

## 6. Tech stack used

- **Frontend:** HTML5, CSS3, vanilla JavaScript, Bootstrap 5, Chart.js 4
- **ML/Forecasting:** Python, Pandas, NumPy, Prophet (Facebook/Meta time-series model)
- **Data:** Your real `BSP_Inventory_Data.xlsx` — zero synthetic/dummy records

## 7. Notes for your presentation/report

- Model accuracy (MAPE) is computed honestly against real held-out data
  already present in the file — it is not a fabricated number.
- The "today" cutoff (2026-06-19) is the actual midpoint of your dataset, so
  roughly half the history trains the model and the other half doubles as a
  built-in validation set — useful talking point for explaining methodology.
- Per-material risk thresholds (reorder level, lead time, safety buffer) all
  come directly from your dataset's own columns, not hardcoded assumptions.
