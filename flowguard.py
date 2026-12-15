from huggingface_hub import snapshot_download

# Download CICIDS-2017 dataset into the project folder
path = snapshot_download(
    repo_id="bvk/CICIDS-2017",
    repo_type="dataset",
    local_dir="CICIDS-2017"
)

print("Dataset downloaded successfully!")
print("Dataset location:", path)

import os

folder = "CICIDS-2017"

print("Files available in dataset folder:")

for file in os.listdir(folder):
    if file.endswith(".csv"):
        size = os.path.getsize(os.path.join(folder, file)) / (1024 * 1024)
        print(file, "-", round(size, 2), "MB")

# Import pandas
import pandas as pd

# Load first five records
df = pd.read_csv("CICIDS-2017/monday.csv", nrows=5)

# Check dataset shape
print(df.shape)

# Display column names
print(df.columns.tolist())

# Display first five records
print(df.head())

# Load the complete Monday dataset
df = pd.read_csv("CICIDS-2017/monday.csv", low_memory=False)

# Check dataset dimensions
print("Dataset Shape:", df.shape)

# Check column data types
print(df.dtypes)

# Check missing values
print(df.isnull().sum())

# Check total missing values
print("Total Missing Values:", df.isnull().sum().sum())

# Check duplicate records
print("Duplicate Records:", df.duplicated().sum())

# Check traffic label distribution
print(df["Label"].value_counts())

# Check attack categories
print(df["Attempted Category"].value_counts())

# Check traffic labels for all five days
import os

folder = "CICIDS-2017"

for file in os.listdir(folder):
    if file.endswith(".csv"):
        data = pd.read_csv(
            os.path.join(folder, file),
            usecols=["Label", "Attempted Category"]
        )

        print("\nFile:", file)
        print(data["Label"].value_counts())

# Check attempted attack categories across all days
for file in os.listdir(folder):
    if file.endswith(".csv"):
        data = pd.read_csv(
            os.path.join(folder, file),
            usecols=["Attempted Category"]
        )

        print("\nFile:", file)
        print(data["Attempted Category"].value_counts())