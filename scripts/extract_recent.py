"""Extract recent headphone models and image links from the full publisher archive."""
import gzip
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ingestion.amazon import PARENT_ID
from src.preprocessing.reviews import product_metadata

raw = Path(__file__).resolve().parents[1] / "data/raw"
for filename, size in (("Electronics.jsonl.gz", 6474438619), ("meta_Electronics.jsonl.gz", 1312900427)):
    if (raw / filename).stat().st_size != size:
        raise ValueError("Expected the original complete archive")

images = {}
chosen = set()
with gzip.open(raw / "meta_Electronics.jsonl.gz", "rb") as source, (raw / "recent_meta.jsonl").open("wb") as meta:
    for i, line in enumerate(source):
        if i >= 1700000:
            raise ValueError("Unexpected metadata size")
        if not re.search(rb'headphone|earbud|headset|earphone|ear bud', line.lower()):
            continue
        record = json.loads(line)
        if (record.get("rating_number") or 0) < 150 or not product_metadata(record):
            continue
        key = record["parent_asin"]
        for img in record.get("images") or []:
            url = img.get("large") or img.get("hi_res") or ""
            if re.fullmatch(r"https://(?:m.media-amazon.com|images-na.ssl-images-amazon.com)/images/I/[a-zA-Z0-9+_.%-]+", url):
                images[key] = url
                break
        if key.startswith(("B0B", "B0C")):
            chosen.add(key.encode())
            meta.write(line)
(raw / "images.json").write_text(json.dumps(images))
with gzip.open(raw / "Electronics.jsonl.gz", "rb") as source, (raw / "recent_reviews.partial").open("wb") as out:
    for i, line in enumerate(source):
        if i >= 45000000 or out.tell() > 3_000_000_000:
            raise ValueError("Unexpected review archive size")
        match = PARENT_ID.search(line)
        if match and match[1] in chosen:
            out.write(line)
(raw / "recent_reviews.partial").replace(raw / "recent_reviews.jsonl")
print(len(images),len(chosen),i)
