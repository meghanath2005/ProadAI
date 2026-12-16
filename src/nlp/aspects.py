"""Aspect extraction and clause-level sentiment for personal audio products."""

import re
from contextlib import nullcontext
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

TERMS = {
    "sound_quality": r"sound(?: quality)?(?!\s+of\b)|audio(?: quality)?|muffled|clarity|treble|distort(?:ion|ed|s)?",
    "bass": r"bass|low end|low frequencies",
    "battery_life": r"batter(?:y|ies)|battery life|run ?time|drains?|lasts? (?:\d+|all day)",
    "charging": r"charg(?:e|es|ed|er|ers|ing)|usb.c|charging case",
    "connectivity": r"bluetooth|connect(?:ed|ing|ion|ions|ivity|s)?|pair(?:s|ing|ed)?(?!\s+of\b)|dropouts?|latency|disconnect(?:s|ed|ing)?",
    "comfort": r"comfort(?:able)?|uncomfortable|fit(?:s|ted|ting)?|ear ?cups?|ear ?tips?|ear ?pads?|hurt(?:s|ing)?|clamp(?:s|ing)?",
    "build_quality": r"build(?: quality)?|materials?|plastic|metal|hinges?|flimsy|sturd(?:y|ier)",
    "durability": r"durab(?:le|ility)|broke|breaks?|broken|snapped|stopped work(?:ing)?|failed|wear(?:s|ing)? out",
    "microphone": r"microphones?|mics?|voice pickup|call quality|phone calls?",
    "noise_cancellation": r"anc|noise cancell?ation|noise cancell?ing|noise reduction|noise isolat(?:ion|ing)|ambient mode|transparency mode|blocks? out (?:the |any )?(?:sound|noise)|sound of .*snor(?:e|ing)",
    "price": r"prices?|cost(?:s)?|value|overpriced|affordab(?:le|ility)|expensive|worth (?:it|the money)|cheap(?:er)?",
    "design": r"design(?:ed)?|style|looks?|colors?|colours?|fold(?:able|s)?|controls?|buttons?",
    "customer_service": r"customer (?:service|support)|warrant(?:y|ies)|refund(?:ed|s)?|return(?:ed|s|ing)?|replacement",
    "packaging": r"packag(?:e|es|ing)|shipping box|unboxing|arriv(?:ed|es) (?:damaged|open)",
}
PATTERNS = {key: re.compile(rf"\b(?:{pattern})\b", re.I) for key, pattern in TERMS.items()}
CLAUSES = re.compile(r"[!?;]+|(?<!\d)\.(?!\d)|\b(?:but|however|whereas|although|yet)\b|(?<=\w),\s+", re.I)
CONJUNCTION = re.compile(r"\band\b", re.I)
POLARITIES = ("negative", "neutral", "positive")
ABSA_COLUMNS = ["review_id", "aspect", "sentiment", "confidence", "clause", "method"]


@dataclass(frozen=True)
class Mention:
    review_id: str
    aspect: str
    sentiment: str
    confidence: float
    clause: str
    method: str


def aspect_candidates(text: str) -> Iterable[tuple[str, str]]:
    """Find taxonomy terms in their local clauses, splitting coordinated aspects."""
    for part in CLAUSES.split(text[:8000]):
        pieces = CONJUNCTION.split(part)
        if len(pieces) > 1 and all(any(pattern.search(fragment) for pattern in PATTERNS.values()) for fragment in pieces):
            clauses = pieces
        else:
            clauses = (part,)
        for clause in clauses:
            clause = clause.strip(" ,-\n")
            for aspect, pattern in PATTERNS.items():
                if pattern.search(clause):
                    yield aspect, clause


def vader_classifier():
    """Set up a lightweight clause scorer with audio-domain sentiment words."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update({"flimsy": -2.1, "drains": -1.7, "muffled": -1.8, "disconnects": -1.8,
                             "distortion": -1.7, "sturdy": 1.8, "crisp": 1.6, "uncomfortable": -2.0})
    return analyzer


def analyze_aspects(reviews: pd.DataFrame, transformer: Path | None = None, *, batch_size: int = 32,
                    device: str = "cuda") -> pd.DataFrame:
    """Score review/aspect clauses with VADER or a locally cached ABSA transformer."""
    pairs = [(row.review_id, aspect, clause) for row in reviews.itertuples(index=False)
             for aspect, clause in aspect_candidates(row.review_text or "")]
    if not pairs:
        return pd.DataFrame(columns=ABSA_COLUMNS)
    if transformer is None:
        vader = vader_classifier()
        scores = []
        for _, _, clause in pairs:
            result = vader.polarity_scores(clause)
            compound = result["compound"]
            polarity = "negative" if compound <= -.05 else "positive" if compound >= .05 else "neutral"
            confidence = abs(compound) if polarity != "neutral" else result["neu"]
            scores.append((polarity, confidence))
        method = "vader_clause"
    else:
        scores = transformer_scores(pairs, transformer, batch_size, device)
        method = "deberta_absa"
    mentions = [asdict(Mention(review_id, aspect, polarity, round(float(confidence), 4), clause, method))
                for (review_id, aspect, clause), (polarity, confidence) in zip(pairs, scores, strict=True)]
    result = pd.DataFrame(mentions, columns=ABSA_COLUMNS).drop_duplicates(["review_id", "aspect", "sentiment", "clause"])
    return result


def transformer_scores(pairs: list[tuple[str, str, str]], checkpoint: Path, batch_size: int,
                       device: str) -> list[tuple[str, float]]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True,
                                                               use_safetensors=True).eval().to(device)
    mapping = {int(key): label.lower() for key, label in model.config.id2label.items()}
    if set(mapping.values()) != set(POLARITIES):
        raise ValueError(f"Unexpected aspect polarity labels: {mapping}")
    unique = sorted({(aspect, clause) for _, aspect, clause in pairs}, key=lambda pair: (len(pair[1]), pair))
    scored = {}
    use_bfloat = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    precision = torch.autocast("cuda", dtype=torch.bfloat16) if use_bfloat else nullcontext()
    try:
        with torch.inference_mode(), precision:
            for start in range(0, len(unique), batch_size):
                batch = unique[start:start + batch_size]
                inputs = tokenizer([clause for _, clause in batch],
                                   [aspect.replace("_", " ") for aspect, _ in batch],
                                   truncation=True, padding=True, max_length=192, return_tensors="pt").to(device)
                probability, classes = model(**inputs).logits.float().softmax(dim=1).max(dim=1)
                scored.update({key: (mapping[index], confidence) for key, index, confidence in
                               zip(batch, classes.cpu().tolist(), probability.cpu().tolist(), strict=True)})
    finally:
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return [scored[(aspect, clause)] for _, aspect, clause in pairs]
