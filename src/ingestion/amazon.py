"""Bounded access to McAuley Lab's Amazon Reviews 2023 Electronics records."""

import gzip
import json
import re
from collections.abc import Iterator
from pathlib import Path
from urllib.request import Request, urlopen

BASE_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
METADATA_URL = f"{BASE_URL}/meta_categories/meta_Electronics.jsonl"
REVIEWS_URL = f"{BASE_URL}/review_categories/Electronics.jsonl"
PARENT_ID = re.compile(rb'"parent_asin"\s*:\s*"([A-Z0-9]{10})"')


def fetch_prefix(url: str, path: Path, mib: int) -> Path:
    """Cache an exact byte range and refuse a full-file response."""
    if mib <= 0:
        raise ValueError("The byte budget must be positive.")
    budget = mib * 1024 ** 2
    if path.is_file() and path.stat().st_size == budget:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".download")
    request = Request(url, headers={"Range": f"bytes=0-{budget - 1}", "Accept-Encoding": "identity"})
    try:
        with urlopen(request, timeout=60) as response:
            content_range = response.headers.get("Content-Range", "")
            if response.status != 206 or not content_range.startswith(f"bytes 0-{budget - 1}/"):
                raise ValueError(f"Expected the requested byte range from {url}.")
            with partial.open("wb") as output:
                remaining = budget
                while remaining:
                    block = response.read(min(remaining, 1024 ** 2))
                    if not block:
                        raise EOFError(f"Incomplete byte range from {url}.")
                    output.write(block)
                    remaining -= len(block)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def json_records(path: Path, products: set[bytes] | None = None) -> Iterator[dict | None]:
    """Read one record at a time and count malformed rows as missing records."""
    open_file = gzip.open if path.suffix == ".gz" else open
    with open_file(path, "rb") as source:
        for line in source:
            if path.name.endswith(".prefix.jsonl") and not line.endswith(b"\n"):
                break
            if products is not None:
                match = PARENT_ID.search(line)
                if match and match.group(1) not in products:
                    continue
            try:
                record = json.loads(line)
            except (ValueError, UnicodeError):
                yield None
                continue
            yield record if isinstance(record, dict) else None
