# Import required libraries
import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np

# Dataset folder
folder = "cleaned_data"

# Store traffic label counts
all_labels = {}

# Read labels from all five datasets
for file in os.listdir(folder):
    if file.endswith(".csv"):

        df = pd.read_csv(
            os.path.join(folder, file),
            usecols=["Label"]
        )

        all_labels[file.replace(".csv", "")] = df["Label"].value_counts()

        del df

# Combine label counts
label_data = pd.DataFrame(all_labels).fillna(0)

# Display traffic label distribution
print("Traffic Label Distribution:")
print(label_data)

# Plot traffic label distribution
label_data.plot(kind="bar", figsize=(14, 7))

plt.title("Network Traffic Distribution Across Five Days")
plt.xlabel("Traffic Labels")
plt.ylabel("Number of Records")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/traffic_label_distribution.png")
plt.show()

# Calculate benign and attack traffic
total_benign = label_data.loc["BENIGN"].sum()
total_attack = label_data.drop(index="BENIGN").sum().sum()

print("\nBenign Traffic:", int(total_benign))
print("Attack Traffic:", int(total_attack))

# Plot benign vs attack traffic
traffic_summary = pd.Series({
    "BENIGN": total_benign,
    "ATTACK": total_attack
})

traffic_summary.plot(
    kind="bar",
    figsize=(7, 5)
)

plt.title("Benign vs Attack Traffic")
plt.xlabel("Traffic Type")
plt.ylabel("Number of Records")
plt.tight_layout()

plt.savefig("outputs/benign_vs_attack.png")
plt.show()

# Analyse numerical features from one dataset
df = pd.read_csv(
    "cleaned_data/friday.csv",
    low_memory=False
)

# Select numerical columns
numeric_df = df.select_dtypes(include="number")

# Display descriptive statistics
print("\nNumerical Feature Statistics:")
print(numeric_df.describe().T.head(20))

# Check infinite values
print("\nInfinite Values:")
print(np.isinf(numeric_df).sum().sum())
del df, numeric_df

df = pd.read_csv("cleaned_data/friday.csv", nrows=1)
print("\nAll Dataset Columns:")
print(df.columns.tolist())

# Select network traffic features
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

print("\nSelected Features:")
print(selected_features)
print("Total Selected Features:", len(selected_features))