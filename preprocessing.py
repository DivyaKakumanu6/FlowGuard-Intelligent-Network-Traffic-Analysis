
# Import required libraries
import pandas as pd
import numpy as np
import os

# Dataset folders
input_folder = "CICIDS-2017"
output_folder = "cleaned_data"

# Create output folder
os.makedirs(output_folder, exist_ok=True)

# Process all five CSV files
for file in os.listdir(input_folder):
    if file.endswith(".csv"):

        print("\nProcessing:", file)

        # Load dataset
        df = pd.read_csv(
            os.path.join(input_folder, file),
            low_memory=False
        )

        original_rows = len(df)

        # Remove duplicate records
        df = df.drop_duplicates()

        # Replace infinite values with missing values
        df = df.replace([np.inf, -np.inf], np.nan)

        # Save cleaned dataset
        output_path = os.path.join(output_folder, file)
        df.to_csv(output_path, index=False)

        print("Original rows:", original_rows)
        print("Cleaned rows:", len(df))
        print("Duplicates removed:", original_rows - len(df))
        print("Missing values:", df.isnull().sum().sum())

        del df

print("\nAll datasets cleaned successfully!")
