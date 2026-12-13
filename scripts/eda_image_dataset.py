
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "images" / "real_vs_fake"

print("=" * 60)
print("DEEPTRUST - IMAGE DATASET EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Load CSV files
splits = {
    "Train": DATASET_DIR / "train.csv",
    "Validation": DATASET_DIR / "valid.csv",
    "Test": DATASET_DIR / "test.csv"
}

for split_name, csv_path in splits.items():

    print(f"\n{'-' * 50}")
    print(f"{split_name.upper()} DATASET")
    print(f"{'-' * 50}")

    df = pd.read_csv(csv_path)

    # Dataset shape
    print("\nDataset Shape:", df.shape)

    # Class distribution
    print("\nClass Distribution:")
    print(df["label_str"].value_counts())

    # Class percentages
    print("\nClass Percentages:")
    print(
        (df["label_str"].value_counts(normalize=True) * 100)
        .round(2)
    )

    # Missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Duplicate records
    print("\nDuplicate Rows:", df.duplicated().sum())

    # Label mapping
    print("\nLabel Mapping:")
    print(pd.crosstab(df["label"], df["label_str"]))

    # Image path validation
    image_paths = [
        DATASET_DIR / str(relative_path)
        for relative_path in df["path"]
    ]

    existing = sum(path.is_file() for path in image_paths)

    print("\nImage Path Validation:")
    print("Total paths:", len(image_paths))
    print("Existing images:", existing)
    print("Missing images:", len(image_paths) - existing)

print("\n" + "=" * 60)
print("EDA BASIC ANALYSIS COMPLETED")
print("=" * 60)
