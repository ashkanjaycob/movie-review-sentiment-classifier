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
