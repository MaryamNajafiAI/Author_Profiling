# -*- coding: utf-8 -*-
"""
Rebuild data/Processed from the PAN 2022 IROSTEREO English training set.

The PAN data may not be redistributed, so the repository keeps only the user ids of the
development split used in the paper (336 / 42 / 42 users, in data/splits/). Put the training
set in data/Raw/en (one XML file per user, plus truth.txt) and run:

    python src/data_prepration/make_splits.py

For each of train, val and test it writes:
    data/Processed/<split>_data.pkl         one [tweets, label] pair per user
    data/Processed/<split>_tweet_level.csv  one row per tweet, columns tweets and labels
"""

import csv
import pickle
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "Raw" / "en"
SPLIT_DIR = ROOT / "data" / "splits"
OUT_DIR = ROOT / "data" / "Processed"


def read_truth(path: Path) -> dict:
    """Map each user id to its label (I or NI) from truth.txt."""
    labels = {}
    with open(path, encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split(":::")
            if len(parts) >= 2:
                labels[parts[0]] = parts[1]
    return labels


def read_tweets(path: Path) -> list:
    """Return one user's tweets in file order."""
    root = ET.parse(path).getroot()
    return [document.text for documents in root for document in documents]


def build_split(user_ids: list, labels: dict) -> list:
    return [[read_tweets(RAW_DIR / f"{user_id}.xml"), labels[user_id]] for user_id in user_ids]


def main() -> None:
    labels = read_truth(RAW_DIR / "truth.txt")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        with open(SPLIT_DIR / f"{split}_users.txt", encoding="utf-8") as file:
            user_ids = [line.strip() for line in file if line.strip()]
        users = build_split(user_ids, labels)
        with open(OUT_DIR / f"{split}_data.pkl", "wb") as file:
            pickle.dump(users, file)
        with open(OUT_DIR / f"{split}_tweet_level.csv", "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["tweets", "labels"])
            for tweets, label in users:
                for tweet in tweets:
                    writer.writerow([tweet, label])
        print(f"{split}: {len(users)} users, {sum(len(tweets) for tweets, _ in users)} tweets")


if __name__ == "__main__":
    main()
