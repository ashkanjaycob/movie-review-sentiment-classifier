# Movie Review Sentiment Classifier

A step-by-step NLP project: classify movie reviews as **negative**, **neutral** or **positive**.
The project goes from simple baselines (TF-IDF) to embeddings and LLMs, and every step is documented.

## Data

[SST-5](https://huggingface.co/datasets/SetFit/sst5) (Stanford Sentiment Treebank), movie review sentences labeled by people.
The 5 original levels are merged into 3 classes. See [docs/decisions.md](docs/decisions.md) for why we did not scrape IMDb.

## Roadmap

| Phase | What                                                | Status      |
| ----- | --------------------------------------------------- | ----------- |
| 1     | Data: choose a source, explore it, build 3 classes  | in progress |
| 2     | Baselines: majority class, rule-based (VADER)       | todo        |
| 3     | Classical ML: TF-IDF + Logistic Regression          | todo        |
| 4     | Error analysis                                      | todo        |
| 5     | Sentence embeddings                                 | todo        |
| 6     | LLM zero-shot (and optional DistilBERT fine-tuning) | todo        |
| 7     | Real reviews from the TMDB API                      | todo        |
| 8     | API and final write-up                              | todo        |

Main metric: **macro-F1** (neutral is the smallest class, so accuracy alone is misleading).

## Setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Project structure

```text
.
├── README.md              project overview, roadmap, how to run
├── requirements.txt       Python packages
├── docs/
│   └── decisions.md       why we made each choice (data source, labels)
├── steps/                 one numbered script per step, run in order
│   ├── 04_explore_data.py       look at SST-5
│   ├── 05_prepare_labels.py     5 labels -> 3 classes, save CSV files
│   └── 06_baseline_majority.py  the "always guess the most common class" baseline
└── data/                  generated CSV files (not in Git)
```

## How to run

Run every script from the project root, in order:

```bash
python steps/04_explore_data.py
python steps/05_prepare_labels.py     # creates data/train.csv, validation.csv, test.csv
python steps/06_baseline_majority.py  # needs the CSV files from step 5
```
