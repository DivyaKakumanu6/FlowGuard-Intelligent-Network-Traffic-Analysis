
import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="FlowGuard | Network Security",
    page_icon="🛡️",
    layout="wide"
)

# Dashboard styling
st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
    color: #1e293b;
}

h1 {
    color: #123b63 !important;
}

h2, h3 {
    color: #176b9b !important;
}

p, label, .stMarkdown {
    color: #334155;
}

.metric-card {
    background: linear-gradient(135deg, #ffffff, #e4f1fb);
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #c7dced;
    text-align: center;
    box-shadow: 0 3px 10px rgba(30, 64, 100, 0.08);
}

.metric-label {
    color: #475569;
    font-size: 15px;
}

.metric-value {
    color: #075985;
    font-size: 27px;
    font-weight: bold;
}

.subtitle {
    color: #52677d;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

# Dashboard heading
st.title("🛡️ FlowGuard")

st.markdown(
    '<p class="subtitle">Intelligent Network Traffic Profiling & Anomaly Detection</p>',
    unsafe_allow_html=True
)

st.markdown("---")

st.markdown("""
FlowGuard analyzes network traffic using the CICIDS-2017 dataset
to explore normal traffic patterns, cyberattack categories,
clustering and potential anomalies.
""")

# Dataset overview
st.header("📊 Dataset Overview")

total_records = 2096808
total_features = 89
benign_records = 1582539
attack_records = 514269

col1, col2, col3, col4 = st.columns(4)

metrics = [
    (col1, "TOTAL RECORDS", f"{total_records:,}"),
    (col2, "FEATURES", str(total_features)),
    (col3, "BENIGN RECORDS", f"{benign_records:,}"),
    (col4, "ATTACK RECORDS", f"{attack_records:,}")
]

for column, label, value in metrics:
    with column:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)

st.caption("Dataset: CICIDS-2017 | Five daily CSV files")

st.markdown("---")

# Traffic distribution
st.header("📈 Traffic Distribution")

traffic_data = pd.DataFrame({
    "Traffic Type": ["Benign", "Attack"],
    "Records": [benign_records, attack_records]
})

chart_col1, chart_col2 = st.columns([2, 1])

with chart_col1:
    st.bar_chart(
        traffic_data.set_index("Traffic Type"),
        color="#38a6d9"
    )

with chart_col2:
    benign_percentage = benign_records / total_records * 100
    attack_percentage = attack_records / total_records * 100

    st.metric("Benign Traffic", f"{benign_percentage:.2f}%")
    st.metric("Attack Traffic", f"{attack_percentage:.2f}%")
    st.info("Attack records include all non-BENIGN labels.")


# Attack Category Distribution
st.markdown("---")
st.header("🚨 Attack Category Distribution")

@st.cache_data
def load_attack_counts():
    data_folder = Path(__file__).parent / "cleaned_data"
    attack_counts = {}

    for file_path in data_folder.glob("*.csv"):
        for chunk in pd.read_csv(
            file_path,
            usecols=["Label"],
            chunksize=100000
        ):
            labels = chunk["Label"].astype(str).str.strip()
            labels = labels[labels.str.upper() != "BENIGN"]

            counts = labels.value_counts()

            for label, count in counts.items():
                attack_counts[label] = (
                    attack_counts.get(label, 0) + count
                )

    return pd.Series(attack_counts).sort_values(ascending=False)


attack_data = load_attack_counts()

if not attack_data.empty:
    st.bar_chart(
        attack_data,
        color="#e67e22"
    )

    st.write("The chart displays the number of records belonging to each attack category.")

    st.dataframe(
        attack_data.rename("Number of Records"),
        use_container_width=True
    )
else:
    st.warning("No attack category data found.")


# Clustering Model Performance
st.markdown("---")
st.header("🧠 Clustering Model Performance")

st.write(
    "Clustering groups network traffic records based on similarities "
    "in their selected features."
)

clustering_results = pd.DataFrame({
    "Model": ["K-Means", "Hierarchical"],
    "Silhouette Score": [0.4300, 0.4312],
    "Davies-Bouldin Index": [0.8670, 1.1436],
    "Calinski-Harabasz Score": [1854.02, 1881.75]
})

st.dataframe(
    clustering_results,
    use_container_width=True,
    hide_index=True
)

st.subheader("Silhouette Score Comparison")

silhouette_data = clustering_results.set_index("Model")[
    ["Silhouette Score"]
]

st.bar_chart(
    silhouette_data,
    color="#2196a6"
)

st.info(
    "A higher Silhouette Score and Calinski-Harabasz Score are generally "
    "better. A lower Davies-Bouldin Index is generally better."
)


# Anomaly Detection - DBSCAN
st.markdown("---")
st.header("🔍 Anomaly Detection - DBSCAN")

st.write(
    "DBSCAN is a density-based clustering algorithm. "
    "It identifies records that do not belong to dense groups as potential anomalies."
)

dbscan_results = pd.DataFrame({
    "Parameter": ["eps = 3", "eps = 2"],
    "Noise Records": [114, 214],
    "Clusters Found": [4, 5],
    "Detected Attacks": [8, 16],
    "Total Attacks": [4715, 4715]
})

st.dataframe(
    dbscan_results,
    use_container_width=True,
    hide_index=True
)

st.subheader("DBSCAN Anomaly Detection Comparison")

st.bar_chart(
    dbscan_results.set_index("Parameter")[
        ["Noise Records", "Detected Attacks"]
    ],
    color=["#e67e22", "#2196a6"]
)

st.warning(
    "DBSCAN detected only a small proportion of attack records in this experiment. "
    "It should not be considered a reliable attack detector based on these results."
)

st.caption(
    "Results are from the 10,000-record sample used in the DBSCAN experiment."
)


# Dimensionality Reduction - PCA and t-SNE
st.markdown("---")
st.header("📉 Dimensionality Reduction")

st.write(
    "PCA and t-SNE help visualize high-dimensional network traffic "
    "data in two dimensions."
)

image_folder = Path(__file__).parent / "outputs"

# PCA Visualization
st.subheader("1. Principal Component Analysis (PCA)")

st.write(
    "PCA reduces the number of features while preserving as much "
    "data variation as possible."
)

pca_path = image_folder / "pca_visualization.png"

if pca_path.exists():
    st.image(
        str(pca_path),
        caption="PCA Visualization of Network Traffic",
        use_container_width=True
    )
    st.metric("Variance Explained by First Two Components", "40.30%")
else:
    st.warning("PCA visualization image was not found.")

# t-SNE Visualization
st.subheader("2. t-SNE Visualization")

st.write(
    "t-SNE helps visualize similarities and local patterns "
    "among network traffic records."
)

tsne_path = image_folder / "tsne_visualization.png"

if tsne_path.exists():
    st.image(
        str(tsne_path),
        caption="t-SNE Visualization of Network Traffic",
        use_container_width=True
    )
else:
    st.warning("t-SNE visualization image was not found.")


# Similarity-Based Network Traffic Analysis
st.markdown("---")
st.header("🔗 Similarity-Based Traffic Analysis")

st.write(
    "Cosine similarity measures how similar two network traffic "
    "records are based on their feature values."
)

st.subheader("Top 5 Similar Records")

similar_records = pd.DataFrame({
    "Rank": [1, 2, 3, 4, 5],
    "Record Number": [255, 916, 959, 1, 663],
    "Similarity Score": [0.9955, 0.9950, 0.9942, 0.9919, 0.9914],
    "Traffic Label": ["Portscan"] * 5
})

st.dataframe(
    similar_records,
    use_container_width=True,
    hide_index=True
)

col1, col2 = st.columns(2)

col1.metric("Precision@5", "1.00")
col2.metric("Recall@5", "0.00174")

st.info(
    "All five retrieved records matched the selected Portscan record. "
    "Precision@5 was 1.00, while Recall@5 was low because only five "
    "records were retrieved from a much larger set of Portscan records."
)

st.caption(
    "Similarity scores are based on the cosine similarity experiment. "
    "Labels were used only to evaluate the retrieved records."
)


# Project Summary and Key Findings
st.markdown("---")
st.header("📌 Project Summary & Key Findings")

st.subheader("Key Findings")

findings = [
    "The cleaned CICIDS-2017 dataset contains 2,096,808 network traffic records.",
    "Benign traffic represents 75.47% of the dataset.",
    "Attack traffic represents 24.53% of the dataset.",
    "K-Means and Hierarchical clustering produced Silhouette Scores of approximately 0.43.",
    "DBSCAN identified potential noise records but detected only a small proportion of attacks.",
    "PCA reduced the selected features to two components explaining 40.30% of the variance.",
    "Cosine Similarity achieved Precision@5 of 1.00 in the selected Portscan experiment."
]

for finding in findings:
    st.markdown(f"- {finding}")

st.markdown("---")

st.subheader("Conclusion")

st.write("""
FlowGuard demonstrates how data science techniques can be applied
to network traffic profiling and anomaly analysis.

The project combines data preprocessing, exploratory data analysis,
clustering, anomaly detection, dimensionality reduction and similarity
analysis to explore network traffic patterns.

The experiments also show that unsupervised clustering and anomaly
detection have limitations when identifying cyberattacks. Further
model improvement and evaluation are required before using such
methods in a real-world security environment.
""")

st.success("FlowGuard Dashboard Completed!")

st.caption(
    "Project: Intelligent Network Traffic Profiling & Anomaly Detection | "
    "Dataset: CICIDS-2017"
)
