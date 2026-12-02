"""
Step 5: Convert the 5 SST-5 labels into 3 classes and save them as CSV files.

Why? Our task has 3 classes: negative / neutral / positive.
SST-5 has 5 levels, so we merge the two negative levels and the two positive levels.

    0 very negative  --+
                       +--> negative
    1 negative       --+
    2 neutral        -----> neutral
    3 positive       --+
                       +--> positive
    4 very positive  --+

Input : SST-5 from Hugging Face
Output: data/train.csv, data/validation.csv, data/test.csv  (columns: text, sentiment)

Run (from the project root):  python steps/05_prepare_labels.py
"""
import textwrap
from pathlib import Path

from datasets import load_dataset

# Translation table: original label number -> our class name.
LABEL_MAP = {
    0: "negative",  # very negative
    1: "negative",  # negative
    2: "neutral",
    3: "positive",  # positive
    4: "positive",  # very positive
}
CLASSES = ["negative", "neutral", "positive"]

ds = load_dataset("SetFit/sst5")

# Create the output folder (only if it does not exist yet).
out_dir = Path("data")
out_dir.mkdir(exist_ok=True)

for part in ["train", "validation", "test"]:
    df = ds[part].to_pandas()

    # New column: apply the translation table to every row.
    df["sentiment"] = df["label"].map(LABEL_MAP)

    # Safety check: every row must have received one of our 3 classes.
    assert df["sentiment"].notna().all(), "some labels were not mapped!"

    # Keep only the two columns we need, and save.
    df = df[["text", "sentiment"]]
    df.to_csv(out_dir / f"{part}.csv", index=False)

    # ------------------------------------------------ readable summary
    print()
    print("=" * 66)
    print(f"{part.upper()}   ({len(df):,} sentences)  ->  saved to data/{part}.csv")
    print("=" * 66)
    for name in CLASSES:
        n = (df["sentiment"] == name).sum()
        percent = n / len(df) * 100
        print(f"  {name:<9} {n:>5,}  {percent:5.1f}%  {'#' * round(percent)}")

    # Only for train: show 2 example sentences of each class, to see what they look like.
    if part == "train":
        print()
        print("  Examples:")
        for name in CLASSES:
            for sentence in df[df["sentiment"] == name]["text"].head(2):
                short = textwrap.shorten(sentence, width=70, placeholder=" ...")
                print(f"    [{name:<8}] {short}")
print()