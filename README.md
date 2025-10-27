# 📊 Data Clustering Analysis and Prediction App

### 🔍 Overview  
This project focuses on **unsupervised learning** techniques — mainly **K-Means**, **Hierarchical Clustering**, and **DBSCAN** — applied on a 2D dataset (`data.csv`).  
The objective is to group data points into meaningful clusters based on their spatial relationships and visualize them interactively using a **Streamlit web application**.

---

## 🧠 Project Workflow

### 1️⃣ Data Preprocessing
- Loaded the dataset `data.csv` containing columns `x` and `y`.  
- Checked for missing values, duplicates, and data distribution.  
- Standardized data using `StandardScaler` to normalize features.  
- Visualized data distribution and boxplots to detect outliers.

### 2️⃣ Exploratory Data Analysis (EDA)
- Visualized the spread of data points using scatter plots.  
- Checked skewness and distribution for both `x` and `y`.  
- Used histograms and boxplots for feature inspection.

### 3️⃣ Dimensionality Reduction (Optional PCA)
- Applied **PCA (Principal Component Analysis)** to verify variance contribution of components.  
- Confirmed that two features (`x`, `y`) capture sufficient variance for clustering.

### 4️⃣ K-Means Clustering
- Determined the optimal number of clusters using the **Elbow Method** (WCSS).  
- Trained the model with **k = 3** clusters.  
- Visualized cluster assignments and centroids.  
- Evaluated performance using **Silhouette Score**.

### 5️⃣ Hierarchical Clustering
- Generated a **dendrogram** using Ward linkage to understand cluster relationships.  
- Applied **Agglomerative Clustering** with 3 clusters.  
- Calculated **Silhouette Score** and visualized the results.

### 6️⃣ DBSCAN Clustering
- Implemented **DBSCAN** with tuned parameters (`eps=40`, `min_samples=2`).  
- Identified noise and dense clusters effectively.  
- Evaluated model clustering using **Silhouette Score**.

## Project Structure
├── data.csv
├── clustering_analysis.ipynb   
├── app.py                      
├── kmeans_model.pkl
├── hc_model.pkl
├── dbscan_model.pkl
├── scaler.pkl
└── README.md

##  Visualizations

Elbow Method graph (to find optimal k)

Dendrogram (Hierarchical Clustering)

Cluster plots for K-Means, Hierarchical, and DBSCAN

Silhouette score results for performance comparison
## Evaluation Metrics
| Algorithm        | Optimal Parameters | Silhouette Score | Remarks                        |
| ---------------- | ------------------ | ---------------- | ------------------------------ |
| **K-Means**      | k = 3              | 0.61             | Distinct and balanced clusters |
| **Hierarchical** | n_clusters = 3     | 0.59             | Moderate separation            |
| **DBSCAN**       | eps = 40           | 0.52             | Identifies noise effectively   |

# Technologies Used

Python 3.10+

## Libraries:

pandas

numpy

matplotlib

seaborn

scikit-learn

scipy

streamlit

pickle