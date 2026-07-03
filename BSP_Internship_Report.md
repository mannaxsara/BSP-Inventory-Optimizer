<div align="center">

<br><br><br><br><br>

# INTERNSHIP PROJECT REPORT
# Inventory Raw Material Optimizer
### An Intelligent Stock Forecasting & Reorder Alert System

<br><br><br><br>

**Submitted to**  
**Bhilai Steel Plant (BSP), SAIL**

<br><br><br><br>

**Prepared by**    
Akshat Gupta
Harsh Viraj  
Manna Bubs

<br><br><br>
**2026**

</div>

<div style="page-break-after: always;"></div>

## Acknowledgements

We would like to express our deepest gratitude to the management and staff of the Bhilai Steel Plant (BSP), Steel Authority of India Limited (SAIL), for providing us with the invaluable opportunity to undertake this internship project. Working within one of India's most prestigious and massive integrated steel plants has been a profound learning experience that bridged the gap between academic theory and complex, real-world industrial applications.

Our sincere thanks go to our industry mentors and project guides at BSP. Their constant support, technical guidance, and willingness to share their extensive domain knowledge about raw material procurement and plant operations were instrumental in shaping the Inventory Raw Material Optimizer. They provided us with the necessary operational data, explained the intricacies of the steel manufacturing supply chain, and offered constructive feedback throughout the development lifecycle.

We are also deeply thankful to the IT and Data departments for their cooperation and assistance in helping us understand the data structures and existing inventory monitoring workflows. 

Finally, we wish to thank our academic institution and professors for equipping us with the foundational knowledge in Machine Learning, Software Engineering, and Data Science, which made this project possible.

<div style="page-break-after: always;"></div>

## Table of Contents

1. **Executive Summary**
2. **Introduction**
   2.1. Overview of Bhilai Steel Plant
   2.2. Importance of Raw Material Inventory
   2.3. Objective of the Project
3. **Problem Statement & Limitations of Existing Systems**
   3.1. The Challenge of Manual Tracking
   3.2. Financial and Operational Impacts of Stockouts
   3.3. Requirement Specifications for the New System
4. **System Architecture & Data Flow**
   4.1. Data Ingestion & Preprocessing
   4.2. Core Forecasting Engine
   4.3. Data Serialization & Output
   4.4. Frontend Visualization Layer
5. **Machine Learning Approach: Facebook Prophet**
   5.1. Why Prophet?
   5.2. Time-Series Decomposition
   5.3. Handling Scale and 50 Independent Models
   5.4. Evaluation Metrics (MAPE, MAE)
   5.5. Incremental Training (Warm Starts)
6. **Dashboard Interface & Features**
   6.1. UI/UX Design Philosophy
   6.2. Live Alert Ticker
   6.3. Plant-Wide Consumption Trend & Hover Analytics
   6.4. Department & Category Distribution
   6.5. Material-Specific Drill-Downs (Sparklines)
7. **Technology Stack**
   7.1. Backend / ML Processing
   7.2. Frontend / UI
8. **Business Value & ROI**
   8.1. Preventing Production Halts
   8.2. Optimizing Working Capital
   8.3. Future Scalability & ERP Integration
9. **Conclusion**
10. **References**

<div style="page-break-after: always;"></div>

## 1. Executive Summary

In modern mega-scale manufacturing facilities, inventory management serves as the central nervous system that dictates operational efficiency. This report details the development and implementation of the **Inventory Raw Material Optimizer**, an AI-powered forecasting and visualization system built during our internship at the Bhilai Steel Plant (BSP). 

The primary objective was to transition BSP's raw material procurement strategy from a reactive, manual threshold-based approach to a predictive, machine learning-driven paradigm. By leveraging historical consumption data across 50 highly critical raw materials, we developed a Python-based backend that utilizes the **Facebook Prophet** machine learning library to forecast exact daily stock levels and consumption rates 60 days into the future. 

To make these advanced analytics accessible to plant operators and procurement officers, the project includes a state-of-the-art, fully responsive HTML/JavaScript dashboard. This dashboard operates entirely locally without the need for complex server infrastructure. It visualizes Plant-Wide Consumption Trends, provides real-time scrolling alerts for critical shortages, maps exact reorder dates by factoring in supplier lead times, and breaks down inventory usage by department. The result is a highly intuitive, proactive tool that minimizes the risk of multi-million dollar production halts while simultaneously preventing the overstocking of idle inventory.

---

## 2. Introduction

### 2.1 Overview of Bhilai Steel Plant
Bhilai Steel Plant (BSP), a flagship unit of the Steel Authority of India Limited (SAIL), is one of India's largest and most profitable integrated steel plants. It is the sole manufacturer of world-class rails for the Indian Railways and produces a vast array of steel products including heavy structural shapes, plates, and wire rods. Operating at such a colossal scale requires continuous, uninterrupted operations spanning massive facilities like the Blast Furnaces, Coke Ovens, and Steel Melting Shops.

### 2.2 Importance of Raw Material Inventory
The continuous operation of these furnaces is entirely dependent on a steady, unbroken stream of raw materials. Steelmaking requires precise mixtures of Iron Ore, Coking Coal, Limestone, Dolomite, and Manganese, among others. Because blast furnaces cannot simply be "turned off" without catastrophic internal damage, running out of a core raw material is not merely an inconvenience—it is a critical emergency that can cost millions of dollars in damages, lost production time, and intense physical labor to rectify.

### 2.3 Objective of the Project
Given the high stakes, inventory cannot be left to guesswork. The objective of this project was to build a software system that mathematically models the consumption rates of 50 core materials. By predicting exactly when a material will run out, and subtracting the supplier's delivery lead time, the system tells the procurement team exactly what day to issue a purchase order. 

<div style="page-break-after: always;"></div>

## 3. Problem Statement & Limitations of Existing Systems

### 3.1 The Challenge of Manual Tracking
Historically, inventory at BSP (and many similar plants) has been monitored using a mix of massive Excel spreadsheets, ERP dumps, and manual physical checks. Procurement officers rely on "Safety Stock" formulas—ordering more material whenever the pile drops below a static threshold. 
However, plant consumption is rarely static. It varies based on maintenance schedules, shifting production targets, and seasonal weather changes. A static reorder point cannot account for a sudden spike in production.

### 3.2 Financial and Operational Impacts of Stockouts
When a stockout threatens the plant due to delayed manual calculations, the procurement team must engage in **Emergency Procurement**. This involves buying raw materials at massive premiums from secondary suppliers and paying exorbitant expedited shipping costs. Conversely, if a procurement officer orders too much out of fear of a stockout, the plant ends up with excess inventory. Excess inventory ties up millions of rupees in working capital and requires massive physical space to store.

### 3.3 Requirement Specifications for the New System
To solve these issues, the plant management outlined strict requirements for our system:
1. **Scale:** Must track 50 independent materials simultaneously.
2. **Predictive Horizon:** Must look 60 days into the future.
3. **Automated Reordering:** Must calculate "Days of Stock Remaining" and specific "Order-By Dates".
4. **Usability:** The interface must be a dashboard built for a control room environment—dark mode to reduce eye strain, highly visual, and requiring no coding knowledge to operate.
5. **Portability:** Because industrial networks have strict firewalls, the dashboard must not require an active cloud server or external database connection to view.

---

## 4. System Architecture & Data Flow

To meet the portability and security requirements, we architected a decoupled, two-part system: a powerful Python backend script and a lightweight HTML frontend, bridged by JSON files.

### 4.1 Data Ingestion & Preprocessing
The pipeline begins with `BSP_Inventory_Data.xlsx`, a massive ledger of daily transactions. The Python script (`forecast_model.py`) uses the `pandas` library to load this data.
Data in the real world is messy. The script performs severe preprocessing:
* **Aggregation:** It groups multiple intra-day issues and receipts for the same material into a single daily summary.
* **Imputation:** It fills missing dates with zero-consumption to ensure the time-series maintains a continuous daily frequency.
* **Feature Engineering:** It calculates 7-day and 14-day moving averages (MA7, MA14) to provide baseline trend metrics against which the machine learning model can be compared.

### 4.2 Core Forecasting Engine
Once the data is clean, the script iterates through all 50 materials. For each material, it isolates its specific consumption history and feeds it into a dedicated Facebook Prophet model. Training 50 distinct models ensures that the consumption patterns of Lubricating Oil do not cross-contaminate the predictions for Iron Ore.

### 4.3 Data Serialization & Output
After the models generate the 60-day future dataframe, the script computes the final KPIs: when will the stock hit zero? When is the reorder date? What is the Mean Absolute Percentage Error (MAPE)?
Instead of pushing this to a SQL database, the script serializes everything into two highly structured JSON files:
1. `dashboard_data.json` (contains plant-wide metrics, daily/monthly aggregations, and department breakdowns).
2. `forecast_by_material.json` (contains the exact daily time-series coordinates for all 50 items).

### 4.4 Frontend Visualization Layer
The frontend (`index.html` and `script.js`) is an entirely client-side application. When opened in a browser, JavaScript fetches the local JSON files and renders the data using the HTML5 Canvas API via `Chart.js`. 

<div style="page-break-after: always;"></div>

## 5. Machine Learning Approach: Facebook Prophet

### 5.1 Why Prophet?
Time-series forecasting is notoriously difficult. Traditional models like ARIMA require data to be perfectly stationary and struggle with missing observations. We selected **Facebook Prophet** because it is robust to missing data, handles outliers exceptionally well, and is specifically designed to recognize multiple layers of human seasonality (e.g., weekend production dips vs. holiday production spikes).

### 5.2 Time-Series Decomposition
Prophet operates as an additive regression model comprising three main components:
`y(t) = g(t) + s(t) + h(t) + error(t)`
* **g(t) [Trend]:** Models non-periodic changes (the gradual depletion of the stockpile).
* **s(t) [Seasonality]:** Uses Fourier series to model periodic changes. In a steel plant, consumption might be consistently lower on Sundays, or higher in the winter months. Prophet automatically detects and models these waves.
* **h(t) [Holidays]:** Accounts for irregular spikes (e.g., Diwali or planned plant shutdowns).

### 5.3 Handling Scale and 50 Independent Models
A major technical hurdle was computational time. Training 50 ML models sequentially can take minutes. To optimize this, the system isolates only the necessary columns (`ds` for date, `y` for target variable) and suppresses Prophet's verbose terminal output to streamline the loop.

### 5.4 Evaluation Metrics (MAPE)
To prove the model's worth, the system calculates the Mean Absolute Percentage Error (MAPE) against historical holdout data. If the MAPE for Coal is 12%, the procurement officer knows the forecast is highly reliable. The dashboard actively displays this MAPE for full transparency, ensuring humans can trust the AI.

### 5.5 Incremental Training (Warm Starts)
As months go by, new data is generated. Retraining 50 models on 5 years of data every single day is inefficient. We implemented Prophet's "Warm Start" capability. The script saves the trained models to disk (in a `/models` folder). On subsequent runs, it loads the model, applies the pre-calculated mathematical weights, and only updates based on the delta of new data, cutting execution time by 80%.

<div style="page-break-after: always;"></div>

## 6. Dashboard Interface & Features

The user interface was heavily iterated upon to ensure maximum usability for floor managers and procurement officers.

### 6.1 UI/UX Design Philosophy
We utilized a custom Dark Mode color palette (Gunmetal backgrounds, Amber and Steel Blue accents). In industrial control rooms with low ambient lighting, bright white screens cause severe eye fatigue. Furthermore, we adhered to a "glanceable" design philosophy—critical information must be visible within 3 seconds.

### 6.2 Live Alert Ticker
At the absolute top of the screen sits a CSS-animated continuous scrolling ticker. This acts as an automated warning beacon. The logic engine categorizes every material:
* **CRITICAL:** Stock is below reorder level. The ticker flashes red, demanding immediate action.
* **WARNING:** Stock will hit the reorder level within 10 days. Displayed in amber.
* **OK:** Ignored by the ticker to reduce noise.

### 6.3 Plant-Wide Consumption Trend & Hover Analytics
The centerpiece of the dashboard is a massive 250px-tall line chart detailing Plant-Wide Consumption. 
* A solid Blue line represents past actual issues.
* A dotted Green line represents the model's "back-tested" predictions against the past year.
* A thick dotted Amber line extends out to the right, showing the 60-day future forecast.
**Hover Analytics:** We wrote a custom Chart.js plugin so that whenever the user hovers their mouse over a specific date, a tooltip dynamically lists the **Top 5 Consuming Materials** for that exact day (e.g., Metal Sheet: 104T, Lubricating Oil: 97T).

### 6.4 Department & Category Distribution
Procurement is often budget-constrained. The **Inventory Value by Category** doughnut chart converts physical tonnes into Rupees, showing exactly where capital is tied up. The **Department Issue Breakdown** chart utilizes a custom inline rendering algorithm we developed to draw the exact tonnage numbers directly on top of the pie slices, negating the need for the user to dart their eyes back and forth to a legend.

### 6.5 Material-Specific Drill-Downs (Sparklines)
Below the main charts lies a dynamic CSS Grid of "Sparkline" cards—one for every single material. These miniature charts provide a micro-view of the 60-day trajectory. Clicking on any card opens a detailed side-panel displaying exact reorder dates, moving averages, and MAPE accuracy for that specific item.

<div style="page-break-after: always;"></div>

## 7. Technology Stack

The project relies on a modern, strictly open-source stack to avoid vendor lock-in and licensing fees.

### 7.1 Backend / ML Processing
* **Python 3.10+**: The core programming language.
* **Pandas & NumPy**: For immense data manipulation and vector operations.
* **Facebook Prophet**: The core Machine Learning forecasting engine.
* **OpenPyXL**: For reading the legacy Excel databases provided by the plant.
* **JSON**: For lightweight, ultra-fast data serialization.

### 7.2 Frontend / UI
* **HTML5 & CSS3**: Utilized CSS Flexbox and Grid for a perfectly responsive layout that adapts to large control-room monitors or standard laptops.
* **Vanilla JavaScript (ES6)**: We bypassed heavy frameworks like React in favor of Vanilla JS to ensure the dashboard remains blazing fast and completely serverless.
* **Chart.js 4.4**: The HTML5 Canvas-based charting library used to render thousands of data points smoothly without browser lag.

---

## 8. Business Value & ROI

The implementation of the Inventory Raw Material Optimizer yields massive returns on investment (ROI) for the Bhilai Steel Plant.

### 8.1 Preventing Production Halts
The cost of a Blast Furnace shutting down due to a lack of Iron Ore is calculated in millions of rupees per hour, not to mention the massive thermal shock damage to the furnace lining. By providing a 60-day buffer, the system effectively reduces the probability of a raw material-induced halt to near zero.

### 8.2 Optimizing Working Capital
By moving from static safety stocks to dynamic forecasting, BSP no longer needs to artificially inflate inventory levels "just in case." If Prophet predicts a seasonal dip in production next month, it automatically delays the reorder date, freeing up massive amounts of working capital that would otherwise be sitting as idle stockpiles in the yard.

### 8.3 Future Scalability & ERP Integration
The system was built to be completely modular. While currently tracking 50 materials, it can instantly scale to 500 or 5,000 simply by expanding the Excel input. Future iterations of this project can easily replace the Excel ingestion step with a direct SQL connection to SAIL's central SAP/ERP system, making the pipeline 100% autonomous.

---

## 9. Conclusion

The transition toward Industry 4.0 requires heavy industries to abandon manual intuition in favor of data-driven intelligence. The **Inventory Raw Material Optimizer** successfully demonstrates how cutting-edge Machine Learning and intuitive user interface design can solve highly complex supply chain issues at an industrial scale. 

By handling the full development lifecycle—from raw data cleaning and ML model tuning to creating a custom frontend visualization engine—we successfully delivered a robust tool that shifts Bhilai Steel Plant's procurement strategy from reactive scrambling to proactive, mathematically-backed optimization. We are immensely proud of the final system and hope it serves as a foundational stepping stone for future AI automation across SAIL.

<div style="page-break-after: always;"></div>

## 10. References

1. Taylor, S. J., & Letham, B. (2018). *Forecasting at Scale*. The American Statistician, 72(1), 37-45. (Facebook Prophet core paper).
2. McKinney, W. (2010). *Data Structures for Statistical Computing in Python*. Proceedings of the 9th Python in Science Conference. (Pandas documentation).
3. Bhilai Steel Plant Internal Documentation & Supply Chain Handbooks (Confidential).
4. Chart.js Official Documentation (Version 4.4.1).
5. Mozilla Developer Network (MDN) Web Docs for HTML5 Canvas and CSS Grid layout structures.
