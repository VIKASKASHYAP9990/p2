import os
import json
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import urllib.request

# Configuration
DATASET_URL = "https://raw.githubusercontent.com/kennedykwangari/Mall-Customer-Segmentation-Data/master/Mall_Customers.csv"
LOCAL_CSV = "Mall_Customers.csv"
CLUSTERED_CSV = "Mall_Customers_Clustered.csv"
JSON_OUTPUT = "customer_data.json"

def download_data():
    """Downloads the Mall Customer Segmentation dataset if not already present."""
    if not os.path.exists(LOCAL_CSV):
        print(f"Downloading dataset from {DATASET_URL}...")
        try:
            urllib.request.urlretrieve(DATASET_URL, LOCAL_CSV)
            print("Download complete.")
        except Exception as e:
            print(f"Error downloading data: {e}")
            # Write a fallback mechanism or raise
            raise
    else:
        print("Local dataset copy found.")

def preprocess_and_analyze():
    """Loads, cleans, clusters, and analyzes the customer data."""
    # 1. Load Data
    df = pd.read_csv(LOCAL_CSV)
    print("Dataset Loaded. Shape:", df.shape)
    
    # Rename columns for ease of use
    df.columns = ['customer_id', 'gender', 'age', 'annual_income', 'spending_score']
    
    # 2. Clean and Check Data
    # Check for missing values
    missing_vals = df.isnull().sum().to_dict()
    print("Missing values per column:", missing_vals)
    
    # 3. Scale Features for Clustering
    # We will use Annual Income and Spending Score for the primary 2D segmentation
    features = ['annual_income', 'spending_score']
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[features])
    
    # 4. K-Means Elbow Method Analysis
    elbow_data = []
    max_k = 10
    
    print("Running K-Means elbow analysis for k=1 to 10...")
    for k in range(1, max_k + 1):
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(scaled_features)
        inertia = float(kmeans.inertia_)
        
        # Calculate silhouette score for k >= 2
        sil_score = 0.0
        if k >= 2:
            labels = kmeans.labels_
            sil_score = float(silhouette_score(scaled_features, labels))
            
        elbow_data.append({
            'k': k,
            'wcss': inertia,
            'silhouette': sil_score
        })
    
    # 5. Fit optimal K-Means (K=5 is standard and optimal for this dataset)
    optimal_k = 5
    print(f"Fitting final K-Means model with k={optimal_k}...")
    kmeans_optimal = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
    df['cluster'] = kmeans_optimal.fit_transform(scaled_features).argmin(axis=1) # Same as .predict/labels_
    df['cluster'] = kmeans_optimal.labels_
    
    # Scale cluster centers back to original feature scale
    centers_scaled = kmeans_optimal.cluster_centers_
    centers_original = scaler.inverse_transform(centers_scaled)
    
    # Define cluster names and descriptions
    # Let's map them to meaningful names based on their characteristics:
    # We will compute the means first to dynamically match names, or we can hardcode maps by inspecting coordinates.
    # Coordinates are: [Annual Income, Spending Score]
    # Standard clusters:
    # 1. Low Income, Low Spending -> "Frugal/Sensible"
    # 2. Low Income, High Spending -> "Spendthrifts/Impulsive"
    # 3. High Income, Low Spending -> "Careful/Cautious"
    # 4. High Income, High Spending -> "Target/Stars"
    # 5. Average Income, Average Spending -> "Standard/Moderate"
    
    cluster_mapping = {}
    for cluster_idx in range(optimal_k):
        income_avg = df[df['cluster'] == cluster_idx]['annual_income'].mean()
        spending_avg = df[df['cluster'] == cluster_idx]['spending_score'].mean()
        
        if income_avg < 40 and spending_avg < 40:
            name = "Sparing/Frugal"
            label = "Low Income, Low Spending"
            strategy = "Focus on discount offers, value deals, and essential products. High price sensitivity."
        elif income_avg < 40 and spending_avg > 60:
            name = "Impulsive Shoppers"
            label = "Low Income, High Spending"
            strategy = "Target with flash sales, loyalty rewards, and engaging low-to-mid ticket impulse items."
        elif income_avg > 70 and spending_avg < 40:
            name = "Cautious/Generous"
            label = "High Income, Low Spending"
            strategy = "Target with premium product quality campaigns, personalized customer service, and long-term utility."
        elif income_avg > 70 and spending_avg > 60:
            name = "Market Stars/VIP"
            label = "High Income, High Spending"
            strategy = "Exclusive club memberships, early access to new collections, high-end personalized offers, and premium packaging."
        else:
            name = "Standard/Moderate"
            label = "Average Income, Average Spending"
            strategy = "Target with standard marketing, regular promotions, product bundle recommendations, and consistent value."
            
        cluster_mapping[cluster_idx] = {
            "name": name,
            "label": label,
            "strategy": strategy,
            "center": [float(income_avg), float(spending_avg)]
        }
        
    print("Cluster Profiles mapped:")
    for idx, info in cluster_mapping.items():
        print(f"Cluster {idx}: {info['name']} ({info['label']})")
        
    # 6. Save Clustered Data to CSV
    df.to_csv(CLUSTERED_CSV, index=False)
    print(f"Clustered data saved to {CLUSTERED_CSV}")
    
    # 7. Generate Cluster Statistics
    cluster_stats = []
    for cluster_idx in range(optimal_k):
        c_data = df[df['cluster'] == cluster_idx]
        total_count = len(c_data)
        gender_counts = c_data['gender'].value_counts().to_dict()
        
        cluster_stats.append({
            "cluster_id": cluster_idx,
            "name": cluster_mapping[cluster_idx]["name"],
            "label": cluster_mapping[cluster_idx]["label"],
            "strategy": cluster_mapping[cluster_idx]["strategy"],
            "size": total_count,
            "percentage": float(total_count / len(df) * 100),
            "avg_age": float(c_data['age'].mean()),
            "avg_income": float(c_data['annual_income'].mean()),
            "avg_spending": float(c_data['spending_score'].mean()),
            "gender_distribution": {k: int(v) for k, v in gender_counts.items()}
        })
        
    # 8. Prepare JSON output
    # Convert dataframe to records
    raw_records = df.to_dict(orient='records')
    
    json_data = {
        "metadata": {
            "total_records": len(df),
            "optimal_k": optimal_k,
            "features_used": features
        },
        "elbow_data": elbow_data,
        "clusters": cluster_stats,
        "raw_data": raw_records
    }
    
    with open(JSON_OUTPUT, 'w') as f:
        json.dump(json_data, f, indent=4)
    print(f"JSON summary data saved to {JSON_OUTPUT}")

if __name__ == "__main__":
    print("Starting customer segmentation analysis pipeline...")
    download_data()
    preprocess_and_analyze()
    print("Pipeline executed successfully.")
