# Import required libraries
import pandas as pd
import numpy as np

# Selected network traffic features
selected_features = [
    "Src Port", "Dst Port", "Protocol", "Flow Duration",
    "Total Fwd Packet", "Total Bwd packets",
    "Total Length of Fwd Packet", "Total Length of Bwd Packet",
    "Fwd Packet Length Mean", "Bwd Packet Length Mean",
    "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std",
    "Fwd Packets/s", "Bwd Packets/s",
    "Packet Length Mean", "Packet Length Std",
    "SYN Flag Count", "ACK Flag Count"
]

# Load Friday dataset
df = pd.read_csv(
    "cleaned_data/friday.csv",
    low_memory=False
)

# Preserve labels for later evaluation
labels = df["Label"]

# Select numerical features
X = df[selected_features].copy()

# Replace infinite values
X = X.replace([np.inf, -np.inf], np.nan)

# Remove rows containing missing values
valid_rows = X.notna().all(axis=1)
X = X.loc[valid_rows]
labels = labels.loc[valid_rows]

# Take a random sample
sample = X.sample(
    n=min(10000, len(X)),
    random_state=42
)

sample_labels = labels.loc[sample.index]

print("Original dataset rows:", len(df))
print("Rows after cleaning:", len(X))
print("Sample size:", len(sample))
print("Number of features:", sample.shape[1])
print("\nSample labels:")
print(sample_labels.value_counts())

# Import StandardScaler
from sklearn.preprocessing import StandardScaler

# Scale selected features
scaler = StandardScaler()

X_scaled = scaler.fit_transform(sample)

print("\nScaled Data Shape:", X_scaled.shape)
print("Scaled Feature Mean:", np.round(X_scaled.mean(axis=0)[:5], 3))
print("Scaled Feature Standard Deviation:", np.round(X_scaled.std(axis=0)[:5], 3))

# Import KMeans
from sklearn.cluster import KMeans

# Apply K-Means clustering
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X_scaled)

# Display cluster distribution
print("\nK-Means Cluster Distribution:")
print(pd.Series(kmeans_labels).value_counts().sort_index())

# Import clustering evaluation metrics
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

# Calculate clustering evaluation scores
print("\nK-Means Evaluation:")
print("Silhouette Score:", silhouette_score(X_scaled, kmeans_labels))
print("Davies-Bouldin Index:", davies_bouldin_score(X_scaled, kmeans_labels))
print("Calinski-Harabasz Score:", calinski_harabasz_score(X_scaled, kmeans_labels))

# Import Agglomerative Clustering
from sklearn.cluster import AgglomerativeClustering

# Apply Hierarchical Clustering
hierarchical = AgglomerativeClustering(n_clusters=3)

hierarchical_labels = hierarchical.fit_predict(X_scaled)

# Display cluster distribution
print("\nHierarchical Cluster Distribution:")
print(pd.Series(hierarchical_labels).value_counts().sort_index())

# Evaluate Hierarchical Clustering
print("\nHierarchical Evaluation:")
print("Silhouette Score:", silhouette_score(X_scaled, hierarchical_labels))
print("Davies-Bouldin Index:", davies_bouldin_score(X_scaled, hierarchical_labels))
print("Calinski-Harabasz Score:", calinski_harabasz_score(X_scaled, hierarchical_labels))

from sklearn.cluster import DBSCAN
from sklearn.metrics import confusion_matrix, classification_report

# Apply DBSCAN
dbscan = DBSCAN(eps=2, min_samples=10)
dbscan_labels = dbscan.fit_predict(X_scaled)

# Display cluster distribution
print("\nDBSCAN Cluster Distribution:")
print(pd.Series(dbscan_labels).value_counts().sort_index())

# Identify potential anomalies
true_labels = (sample_labels != "BENIGN").astype(int)
predicted_labels = (dbscan_labels == -1).astype(int)

# Evaluate anomaly detection
print("\nDBSCAN Anomaly Detection Evaluation:")
print("Confusion Matrix:")
print(confusion_matrix(true_labels, predicted_labels))

print("\nClassification Report:")
print(classification_report(true_labels, predicted_labels, zero_division=0))

from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Display explained variance
print("\nPCA Explained Variance:")
print(pca.explained_variance_ratio_)
print("Total Explained Variance:", pca.explained_variance_ratio_.sum())

# Visualize PCA results
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=sample_labels.map(
    lambda x: 0 if x == "BENIGN" else 1
), cmap="coolwarm", s=5)

plt.title("FlowGuard - PCA Visualization")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.savefig("outputs/pca_visualization.png")
plt.close()

print("PCA visualization saved successfully!")

from sklearn.manifold import TSNE

# Apply t-SNE on a smaller sample
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
X_tsne = tsne.fit_transform(X_scaled[:2000])

# Visualize t-SNE results
plt.figure(figsize=(8, 6))
plt.scatter(
    X_tsne[:, 0],
    X_tsne[:, 1],
    c=sample_labels.iloc[:2000].map(
        lambda x: 0 if x == "BENIGN" else 1
    ),
    cmap="coolwarm",
    s=5
)

plt.title("FlowGuard - t-SNE Visualization")
plt.xlabel("Dimension 1")
plt.ylabel("Dimension 2")
plt.savefig("outputs/tsne_visualization.png")
plt.close()
print("t-SNE visualization saved successfully!")

from sklearn.metrics.pairwise import cosine_similarity

# Calculate cosine similarity
similarity_matrix = cosine_similarity(X_scaled[:1000])

# Select the first record
query_index = 0

# Find the most similar records
similarity_scores = similarity_matrix[query_index]

similar_indices = np.argsort(similarity_scores)[::-1][1:6]

print("\nCosine Similarity Results:")
for index in similar_indices:
    print(
        "Record:", index,
        "Similarity:", round(similarity_scores[index], 4),
        "Label:", sample_labels.iloc[index]
    )

    # Evaluate Precision@K and Recall@K
query_label = sample_labels.iloc[query_index]

relevant_records = sample_labels == query_label
relevant_records.iloc[query_index] = False

retrieved_records = sample_labels.iloc[similar_indices]

relevant_retrieved = (retrieved_records == query_label).sum()

precision_at_5 = relevant_retrieved / 5
recall_at_5 = relevant_retrieved / relevant_records.sum()

print("\nSimilarity Evaluation:")
print("Query Label:", query_label)
print("Precision@5:", precision_at_5)
print("Recall@5:", recall_at_5)

from sklearn.pipeline import make_pipeline

# Create reusable machine learning pipeline
flowguard_pipeline = make_pipeline(
    StandardScaler(),
    KMeans(n_clusters=3, random_state=42, n_init=10)
)

# Train pipeline
flowguard_pipeline.fit(sample)

# Predict clusters
pipeline_predictions = flowguard_pipeline.predict(sample)

print("\nPipeline Results:")
print("Pipeline created and trained successfully!")
print("Predictions:", len(pipeline_predictions))
print("Clusters:", pd.Series(pipeline_predictions).nunique())