# 🛡️ FlowGuard
## Intelligent Network Traffic Profiling & Anomaly Detection

### Project Overview
FlowGuard is a network traffic analysis project using the CICIDS-2017 dataset. It applies data science and machine learning techniques to explore normal network behaviour, identify attack patterns and detect potential anomalies.

### Dataset
- Dataset: CICIDS-2017
- Original features: 89
- Cleaned records: 2,096,808
- Benign records: 1,582,539
- Attack records: 514,269

The dataset contains five daily CSV files. The original and cleaned CSV files are not included in this repository because of their large file sizes.

### Project Workflow
1. Data Understanding
2. Data Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Selection and Scaling
5. K-Means Clustering
6. Hierarchical Clustering
7. DBSCAN Anomaly Detection
8. PCA and t-SNE Visualization
9. Cosine Similarity Analysis
10. Streamlit Dashboard

### Techniques and Results

| Technique | Result |
|---|---|
| K-Means | Silhouette Score: 0.4300 |
| Hierarchical Clustering | Silhouette Score: 0.4312 |
| DBSCAN | Tested with two parameter settings |
| PCA | 40.30% variance explained by first two components |
| Cosine Similarity | Precision@5: 1.00 |

DBSCAN detected only a small proportion of attack records in the experiment. Further model improvement is required.

### Dashboard
The Streamlit dashboard presents:
- Dataset overview
- Benign vs attack traffic distribution
- Attack category distribution
- Clustering evaluation
- DBSCAN anomaly detection
- PCA and t-SNE visualizations
- Cosine similarity results

### Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit

### Project Structure
- `flowguard.py`
- `dataunderstanding.py`
- `preprocessing.py`
- `eda.py`
- `modeling.py`
- `flowguard_dashboard.py`
- `outputs/`

### How to Run the Dashboard

Install the required libraries and run:

```bash
python -m streamlit run flowguard_dashboard.py
```

### Conclusion
FlowGuard demonstrates how machine learning and data analysis techniques can be used to understand network traffic patterns and explore potential cybersecurity anomalies. The results also highlight the limitations of unsupervised learning techniques for attack detection.
