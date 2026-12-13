
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "images" / "real_vs_fake"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

splits = {
    "Train": "train.csv",
    "Validation": "valid.csv",
    "Test": "test.csv"
}

counts = {}

for split, filename in splits.items():
    df = pd.read_csv(DATASET_DIR / filename)
    counts[split] = df["label_str"].value_counts()

results = pd.DataFrame(counts).fillna(0)

# Chart 1: Image counts
ax = results.T.plot(
    kind="bar",
    figsize=(9, 5),
    rot=0
)

ax.set_title("Real vs Fake Image Distribution")
ax.set_xlabel("Dataset Split")
ax.set_ylabel("Number of Images")
ax.legend(title="Class")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=300)
plt.show()
plt.close()

# Chart 2: Class percentages
percentages = results.T.div(results.T.sum(axis=1), axis=0) * 100

ax = percentages.plot(
    kind="bar",
    figsize=(9, 5),
    rot=0
)

ax.set_title("Real vs Fake Class Percentage")
ax.set_xlabel("Dataset Split")
ax.set_ylabel("Percentage (%)")
ax.legend(title="Class")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "class_percentages.png", dpi=300)
plt.show()
plt.close()

print("EDA VISUALIZATIONS COMPLETED")
print("Saved at:", OUTPUT_DIR)
