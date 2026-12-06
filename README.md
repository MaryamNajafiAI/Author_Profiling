# Identifying ironic content spreaders on Twitter (PAN @ CLEF 2022)

[![Paper](https://img.shields.io/badge/CEUR--WS-Vol--3180%20p.%202687-176B70?style=flat-square)](https://ceur-ws.org/Vol-3180/paper-224.pdf)
[![PAN 2022](https://img.shields.io/badge/PAN%202022-IROSTEREO-555?style=flat-square)](https://pan.webis.de/clef22/pan22-web/author-profiling.html)
[![Python 3.8](https://img.shields.io/badge/python-3.8-555?style=flat-square)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-555?style=flat-square)](LICENSE)

Code for our system in the PAN 2022 author-profiling task **IROSTEREO**: given 200 tweets from a
Twitter user, decide whether the user spreads irony and stereotypes (`I`) or not (`NI`).

Our hypothesis is that what a user writes reflects who they are. The system therefore combines the
author's psychometric traits (emotion and personality), the context of their tweets (SBERT and T5)
and the irony in them, and classifies users with gradient boosting.

## Results

| Evaluation | Accuracy |
|---|---|
| 5-fold cross-validation, IROSTEREO training set | 95.00% |
| 10-fold cross-validation, IROSTEREO training set | 93.81% |
| Official PAN 2022 test set | 88.89% |

## Approach

```mermaid
flowchart LR
    U[200 tweets of a user] --> S[SBERT embeddings]
    U --> I[T5 irony classifier]
    U --> E[T5 emotion model]
    U --> P[T5 personality model]
    S & I & E & P --> M[Mean over tweets,<br/>concatenate]
    M --> G[Gradient boosting]
    G --> Y[I / NI]
```

1. **Tweet level.** A T5 encoder is fine-tuned to recognise irony in single tweets; its penultimate
   layer is the irony feature of a tweet.
2. **User level.** For each user, SBERT, irony, emotion and personality vectors are averaged over the
   200 tweets and concatenated.
3. **Classifier.** A gradient boosting classifier labels each user.

## Data

The tweets are not part of this repository: the data belongs to the PAN organisers and is shared under
their terms. Request the IROSTEREO dataset from the
[PAN @ CLEF 2022 author profiling task](https://pan.webis.de/clef22/pan22-web/author-profiling.html)
and place it as follows:

```
data/Raw/en/                                      # English training set: one XML file per user, plus truth.txt (420 users, 200 tweets each)
data/Raw/pan22-author-profiling-test-2022-04-22/  # official test set (180 users)
```

[`data/splits/`](data/splits) lists the users of the development split used in the paper (336 / 42 / 42
users). [`src/data_prepration/make_splits.py`](src/data_prepration/make_splits.py) rebuilds
`data/Processed/` from it: one `[tweets, label]` pair per user (`<split>_data.pkl`) and one row per
tweet (`<split>_tweet_level.csv`), the same files the experiments used.

## Setup and pipeline

```bash
python3.8 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cd src                          # some default paths are relative to src/
python data_prepration/make_splits.py   # 0. build data/Processed from data/Raw/en and data/splits
python tweet_level_trainer.py   # 1. fine-tune the T5 irony classifier
python user_level_trainer.py    # 2. build user features and train gradient boosting
python inferencer.py            # 3. one PAN XML file per test user
```

The language model defaults to `t5-large` and the
SBERT model to `sentence-transformers/all-mpnet-base-v2`; both accept any Hugging Face id or local
directory (the paper's exact SBERT checkpoint is not recorded). The emotion and personality models
are trained separately; the user-level steps read their checkpoints from `assets/emotion/` and
`assets/personality/`. Every option is in [`src/configuration/config.py`](src/configuration/config.py).

## Citation

```bibtex
@inproceedings{tavan2022irony,
  title     = {Identifying Ironic Content Spreaders on Twitter Using Psychometrics, Contextual and Ironic Features with Gradient Boosting Classifier},
  author    = {Tavan, Ehsan and Najafi, Maryam and Moradi, Reza},
  booktitle = {Working Notes of the Conference and Labs of the Evaluation Forum (CLEF 2022)},
  series    = {CEUR Workshop Proceedings},
  volume    = {3180},
  pages     = {2687--2697},
  year      = {2022},
  url       = {https://ceur-ws.org/Vol-3180/paper-224.pdf}
}
```

## License

MIT. Team MarSan: [Ehsan Tavan](https://github.com/Ehsan-Tavan), [Maryam Najafi](https://github.com/MaryamNajafiAI) and Reza Moradi.
