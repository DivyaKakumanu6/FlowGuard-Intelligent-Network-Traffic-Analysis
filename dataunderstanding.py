# Import required libraries
import pandas as pd
import os

# Dataset folder
folder = "CICIDS-2017"

# Check data quality for each day
for file in os.listdir(folder):
    if file.endswith(".csv"):

        df = pd.read_csv(
            os.path.join(folder, file),
            low_memory=False
        )

        print("\nFile:", file)
        print("Shape:", df.shape)
        print("Missing Values:", df.isnull().sum().sum())
        print("Duplicate Records:", df.duplicated().sum())

        del df

        # Inspect duplicate records in Thursday data
df = pd.read_csv("CICIDS-2017/thursday.csv", low_memory=False)

duplicates = df[df.duplicated()]

print("Duplicate rows:")
print(duplicates.head())

print("Duplicate count:", len(duplicates))

# Count duplicate records by traffic label
print(duplicates["Label"].value_counts())

# Remove exact duplicate records
df = df.drop_duplicates()

print("Duplicates after cleaning:", df.duplicated().sum())


# Import required libraries
import pandas as pd
import os

# Dataset folder
folder = "CICIDS-2017"

# Check data types for all five files
for file in os.listdir(folder):
    if file.endswith(".csv"):

        df = pd.read_csv(
            os.path.join(folder, file),
            low_memory=False
        )

        print("\nFile:", file)
        print("Data types:")
        print(df.dtypes.value_counts())
        print("Text columns:", df.select_dtypes(include="str").columns.tolist())
        del df

