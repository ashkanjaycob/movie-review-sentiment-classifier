"""
Step 4: Load the SST-5 sentiment dataset and print a readable summary of it.

Input : SST-5 from Hugging Face
Output: printed report only (split sizes, example sentences, label counts)

Run (from the project root):  python steps/04_explore_data.py
"""

import textwrap

from datasets import load_dataset

# Width of the printed report, in characters
WIDTH = 70


def print_header(title):
    """Print a section title between two divider lines."""
    print()
    print("=" * WIDTH)
    print(title)
    print("=" * WIDTH)


# Download the dataset from Hugging Face (later runs reuse the cached copy)
ds = load_dataset("SetFit/sst5")

# The dataset comes pre-divided into splits, so show how big each one is
print_header("DATASET SPLITS")
for name, split in ds.items():
    print(f"{name:<12}{split.num_rows:>8,} rows")
print(f"\nColumns: {', '.join(ds['train'].column_names)}")

# Convert the training split to a pandas DataFrame, which is easier to explore
train = ds["train"].to_pandas()

# Show a few examples, wrapping long text so it stays easy to read
print_header("FIRST 5 TRAINING EXAMPLES")
for number, row in enumerate(train.head(5).itertuples(), start=1):
    print(f"\n{number}. [{row.label}: {row.label_text}]")
    print(textwrap.fill(row.text, width=WIDTH,
                        initial_indent="   ", subsequent_indent="   "))

# Count the examples per label, ordered by label number (0, 1, 2, ...)
counts = train.groupby(["label", "label_text"]).size()

print_header("TRAINING EXAMPLES PER LABEL")
print(f"{'Label':<20}{'Count':>7}{'Share':>9}")
print("-" * WIDTH)
for (label, label_text), count in counts.items():
    share = count / len(train)
    # One block for every 1% of the data, to compare label sizes at a glance
    bar = "█" * round(share * 100)
    print(f"{f'{label}: {label_text}':<20}{count:>7,}{share:>9.1%}  {bar}")
print("-" * WIDTH)
print(f"{'Total':<20}{len(train):>7,}")
