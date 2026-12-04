import pandas as pd
from pathlib import Path

files = [
    "ablation_baseline.csv",
    "ablation_parent_child.csv",
    "ablation_compression.csv",
    "ablation_full_advanced.csv",
]

base_path = Path("data/evaluation")

for filename in files:
    df = pd.read_csv(base_path / filename)

    print("\n" + "=" * 65)
    print(filename)
    print("=" * 65)

    missing = df[df["faithfulness"].isna()]

    if missing.empty:
        print("No missing faithfulness scores.")
    else:
        print("Questions with missing faithfulness scores:")

        for _, row in missing.iterrows():
            print("\nQuestion:", row["user_input"])
            print("Response:", row["response"][:500])
            print("Reference:", row["reference"][:500])