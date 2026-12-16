"""Score manual review-level aspect and polarity annotations."""

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from src.nlp.aspects import POLARITIES


def prf(gold: set, predicted: set) -> dict:
    joined = len(gold & predicted)
    precision = joined / len(predicted) if predicted else 0
    recall = joined / len(gold) if gold else 0
    return {"precision": precision, "recall": recall, "f1": 2 * joined / (len(gold) + len(predicted)) if gold or predicted else 0,
            "gold_count": len(gold), "predicted_count": len(predicted)}


def evaluate_aspects(aspects: pd.DataFrame, annotations: Path) -> dict:
    manual = json.loads(annotations.read_text(encoding="utf-8"))
    if not manual:
        return {"status": "missing_annotations"}
    identifiers = {entry["review_id"] for entry in manual}
    gold = {(entry["review_id"], aspect, sentiment) for entry in manual for aspect, sentiment in entry["labels"]}
    prediction = aspects[aspects["review_id"].isin(identifiers)]
    produced = set(prediction[["review_id", "aspect", "sentiment"]].itertuples(index=False, name=None))
    polarity_gold = {(review_id, aspect): sentiment for review_id, aspect, sentiment in gold}
    unique = prediction.sort_values("confidence", ascending=False).drop_duplicates(["review_id", "aspect"])
    polarity_pred = {(row.review_id, row.aspect): row.sentiment for row in unique.itertuples(index=False)}
    shared = sorted(polarity_gold.keys() & polarity_pred.keys())
    negative_gold = {item for item in gold if item[-1] == "negative"}
    return {"status": "evaluated", "annotated_reviews": len(identifiers), "matched_polarity_pairs": len(shared),
            "aspect_extraction": prf({item[:2] for item in gold}, {item[:2] for item in produced}),
            "aspect_and_polarity": prf(gold, produced),
            "matched_macro_f1": float(f1_score([polarity_gold[key] for key in shared], [polarity_pred[key] for key in shared],
                                               labels=POLARITIES, average="macro", zero_division=0)) if shared else None,
            "negative_end_to_end_recall": len(negative_gold & produced) / len(negative_gold) if negative_gold else None}
