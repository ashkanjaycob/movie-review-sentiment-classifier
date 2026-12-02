"""
Step 6: The "dumb" baseline. A model that ignores the sentence and always
answers with the most common class in the training data.

Why? To know what a BAD score looks like. Every real model must beat this one.
If a model scores 0.60 and the dumb model scores 0.41, we know 0.60 means something.

Input : data/train.csv, data/validation.csv  (made in step 5)
Run   : python steps/06_baseline_majority.py     (from the project root)

Needs : python -m pip install scikit-learn
"""
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

CLASSES = ["negative", "neutral", "positive"]

train = pd.read_csv("data/train.csv")
val = pd.read_csv("data/validation.csv")

# 1) "Training": find the most common class in the training data.
majority_class = train["sentiment"].mode()[0]

# 2) "Prediction": answer with that class for every validation sentence.
y_true = val["sentiment"]
y_pred = [majority_class] * len(val)

# 3) Scores.
accuracy = accuracy_score(y_true, y_pred)
macro_f1 = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
recalls = recall_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)

print()
print("=" * 60)
print("Baseline: always answer the most common class")
print("=" * 60)
print(f"  Most common class in train : {majority_class}")
print(f"  Validation sentences       : {len(val):,}")
print()
print(f"  Accuracy  : {accuracy:.3f}   (share of correct answers)")
print(f"  Macro-F1  : {macro_f1:.3f}   (our main metric: all 3 classes count equally)")
print()
print("  Recall per class (of all real sentences of a class, how many did we find?):")
for name, r in zip(CLASSES, recalls):
    print(f"    {name:<9} {r:5.1%}  {'#' * round(r * 20)}")
print()
print("  Read this as: any real model must beat these numbers,")
print("  especially the macro-F1 and the neutral recall.")
print()