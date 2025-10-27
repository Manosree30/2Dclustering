import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# Page setup
st.set_page_config(page_title="📊 K-Means Clustering Prediction App", page_icon="📈", layout="centered")
st.title("📊 K-Means Clustering Prediction App")
st.caption("Predict which cluster your data point belongs to using a pre-trained K-Means model.")

# Load model and scaler
with open("kmeans_model.pkl", "rb") as f:
    kmeans = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Input fields
st.markdown("### 📥 Enter Feature Values (X, Y)")
x_val = st.number_input("Enter X value", min_value=-1000.0, max_value=1000.0, value=450.0, step=10.0)
y_val = st.number_input("Enter Y value", min_value=-1000.0, max_value=1000.0, value=350.0, step=10.0)

# Convert to DataFrame
input_df = pd.DataFrame({'x': [x_val], 'y': [y_val]})

# Scale input
X_scaled = scaler.transform(input_df)

# Predict cluster
if st.button("🔍 Predict Cluster"):
    label = int(kmeans.predict(X_scaled)[0])

    # Cluster descriptions (example – adjust as per your dataset)
    cluster_desc = {
        0: "🟢 Cluster 0 – Points near the lower-left region (low X, low Y).",
        1: "🔵 Cluster 1 – Mid-range points with moderate X and Y values.",
        2: "🟣 Cluster 2 – High X or Y values (upper or right region)."
    }

    desc = cluster_desc.get(label, "No description available.")

    st.success(f"📌 Predicted Cluster: {label}")
    st.info(desc)

    st.markdown(f"**Scaled Values:** X = {X_scaled[0][0]:.3f}, Y = {X_scaled[0][1]:.3f}")

# Developer footer
st.markdown("---")
st.caption("Developed by **Manosree Nagarajan** 💻")
