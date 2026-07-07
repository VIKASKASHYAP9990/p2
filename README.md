# Aura Segment - Customer Segmentation Analysis

A behavioral customer segmentation analysis system that groups customers into distinct marketing personas based on their annual income and spending behaviors. Features a step-by-step Jupyter Notebook workflow and an interactive glassmorphic web dashboard to explore clusters and marketing strategies.

---

## 🚀 Key Features

*   **Python Clustering Pipeline**: Auto-downloads and cleans the classic Mall Customer dataset, runs K-Means clustering, scales features using `StandardScaler`, and dynamically profiles cohorts.
*   **Optimal Cluster Determination**: Includes validations for $K=1 \dots 10$ using the WCSS Elbow Method and Silhouette Analysis (validating that $K=5$ is optimal).
*   **Annotated Jupyter Notebook**: Walkthrough of the entire data science process from ingestion, EDA distributions, K-Means fitting, and segment profiling.
*   **Interactive Web Dashboard**:
    *   **Live Metrics**: Live metrics displaying aggregate size, average income, spend scores, and age.
    *   **Data Controls**: Filter customer data dynamically by gender and range slider for age.
    *   **2D Behavioral Map**: Interactive scatter plot of Income vs. Spending with responsive tooltips and centroids.
    *   **Business Strategy Deck**: Dynamically updates customer segment personas, gender ratios, average ages, and marketing checklist strategies.

---

## 🛠️ Project Structure

```
customer-segmentation-analysis/
├── Mall_Customers.csv             # Downloaded dataset copy
├── Mall_Customers_Clustered.csv   # Clustered dataset with segment labels
├── customer_data.json             # Structured JSON data used by the web UI
├── segment.py                     # Python clustering pipeline script
├── customer_segmentation.ipynb    # Python Jupyter Notebook documentation
├── index.html                     # Dashboard HTML template
├── style.css                      # Premium glassmorphic styling
├── app.js                         # Interactive dashboard logic
└── requirements.txt               # Dependencies file
```

---

## 💻 Setup & Run Instructions

### 1. Pre-requisites & Installations
Install python libraries needed for clustering:
```bash
pip install -r requirements.txt
```

### 2. Run Data Modeling Pipeline
Run the python script to download, clean, cluster, and export data:
```bash
python segment.py
```
This updates the JSON model data and saves a clustered CSV spreadsheet.

### 3. Open the Interactive Dashboard
You can access the dashboard in three ways:

1.  **Online (Recommended for Mobile/Other Devices)**:
    Access the live deployed site directly on any device:
    👉 **[https://vikaskashyap9990.github.io/p2/](https://vikaskashyap9990.github.io/p2/)**

2.  **Directly in Browser**: Double-click `index.html` or open it with any web browser.
3.  **Using a Local HTTP Server** (For local development):
    Run the server in this folder using Python:
    ```bash
    # Run the server on port 8000 (or another port if 8000 is occupied by another project):
    python -m http.server 8000
    ```
    *   **To access on this computer**: Open [http://localhost:8000](http://localhost:8000) in your browser.
    *   **Note on Mobile Access**: Accessing via local IP (e.g., `http://192.168.1.4:8000`) can sometimes fail if your computer's firewall blocks incoming connections or your Wi-Fi router has access point isolation enabled. If this occurs, use the online GitHub Pages link above.

---

## 📊 Identified Customer Personas

Through clustering analysis, 5 distinct behavioral segments were mapped:

1.  **Market Stars / VIP** (High Income, High Spending): Target with premium packages, early collections access, and loyalty rewards.
2.  **Cautious Shoppers** (High Income, Low Spending): Focus on high-utility items, warranty programs, and long-term durability.
3.  **Standard / Moderate** (Average Income, Average Spending): Focus on regular seasonal promos and value bundles.
4.  **Impulsive Shoppers** (Low Income, High Spending): Target with flash sales, mobile notifications, and trend-focused items.
5.  **Sparing / Frugal** (Low Income, Low Spending): Focus on clearance campaigns, essential items, and price discount structures.
