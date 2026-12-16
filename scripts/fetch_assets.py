"""Download authorized public data or model files into the project cache."""

import argparse
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
AUTHOR = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"
HUB = "https://huggingface.co"
MODELS = {
    "deberta-absa": ("yangheng/deberta-v3-base-absa-v1.1", "10c9dff", (
        "config.json", "model.safetensors", "spm.model", "tokenizer_config.json",
        "special_tokens_map.json", "added_tokens.json")),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "1110a24", (
        "config.json", "model.safetensors", "modules.json", "sentence_bert_config.json", "1_Pooling/config.json",
        "config_sentence_transformers.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
        "vocab.txt")),
}
OFFICIAL_BYTES = {"Electronics.jsonl.gz": 6474438619, "meta_Electronics.jsonl.gz": 1312900427}


def fetch(url: str, destination: Path) -> None:
    """Cache a completed file and validate the advertised byte count when available."""
    if destination.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    existing = partial.stat().st_size if partial.exists() else 0
    request = Request(url, headers={"Range": f"bytes={existing}-"} if existing else {})
    with urlopen(request, timeout=90) as response:
        resumed = bool(existing and response.status == 206
                       and response.headers.get("Content-Range", "").startswith(f"bytes {existing}-"))
        start = existing if resumed else 0
        expected = int(response.headers.get("Content-Length", "0"))
        with partial.open("ab" if resumed else "wb") as output:
            shutil.copyfileobj(response, output, 1024 * 1024)
        if expected and partial.stat().st_size != start + expected:
            raise IOError(f"Incomplete download for {destination.name}. Run the same command to resume.")
    partial.replace(destination)
    print(f"Saved {destination.relative_to(ROOT)} ({destination.stat().st_size:,} bytes)", flush=True)


def fetch_official(tasks: list[tuple[str, Path]]) -> None:
    """Resume large publisher files from verified 32 MiB ranges."""
    chunks = []
    plans = []
    size = 32 * 1024 ** 2
    for url, destination in tasks:
        length = OFFICIAL_BYTES[destination.name]
        if destination.is_file() and destination.stat().st_size == length:
            continue
        staging = ROOT / ".runtime" / "download-parts" / destination.name
        staging.mkdir(parents=True, exist_ok=True)
        parts = []
        for start in range(0, length, size):
            stop = min(start + size, length) - 1
            name = staging / f"{start:011}.part"
            parts.append(name)
            chunks.append((url, start, stop, length, name))
        plans.append((destination, length, parts))

    def get_chunk(chunk: tuple[str, int, int, int, Path]) -> None:
        url, start, stop, full_length, name = chunk
        length = stop - start + 1
        if name.is_file() and name.stat().st_size == length:
            return
        temporary = name.with_suffix(".partial")
        for attempt in range(4):
            result = subprocess.run(["curl", "--silent", "--show-error", "--fail", "--location", "--max-time", "150",
                                     "--max-filesize", str(length), "--range", f"{start}-{stop}",
                                     "--write-out", "%{http_code} %header{content-range}",
                                     "--output", str(temporary), url], capture_output=True, text=True, check=False)
            if (result.returncode == 0 and result.stdout.strip() == f"206 bytes {start}-{stop}/{full_length}" and temporary.is_file()
                    and temporary.stat().st_size == length):
                temporary.replace(name)
                return
            time.sleep(2 ** attempt)
        raise IOError(f"Publisher did not return {name.parent.name} bytes {start}-{stop}: {result.stderr[-300:]}")

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(get_chunk, chunks))
    for destination, length, parts in plans:
        temporary = destination.with_suffix(".partial")
        with temporary.open("wb") as output:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, output, 1024 * 1024)
        if temporary.stat().st_size != length:
            raise IOError(f"Unexpected length for {destination.name}")
        temporary.replace(destination)
        for part in parts:
            part.unlink()
        print(f"Saved {destination.relative_to(ROOT)} ({length:,} bytes)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=["official", "official-hf", "models", *MODELS])
    args = parser.parse_args()
    paths = {"Electronics.jsonl": "review_categories", "meta_Electronics.jsonl": "meta_categories"}
    if args.asset.startswith("official"):
        suffix = ".gz" if args.asset == "official" else ""
        base = AUTHOR if suffix else f"{HUB}/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
        tasks = [(f"{base}/{directory}/{name}{suffix}", ROOT / "data" / "raw" / f"{name}{suffix}")
                 for name, directory in paths.items()]
    else:
        names = MODELS if args.asset == "models" else (args.asset,)
        tasks = [(f"{HUB}/{repo}/resolve/{revision}/{file}", ROOT / "models" / "pretrained" / name / file)
                 for name in names for repo, revision, files in (MODELS[name],) for file in files]
    if args.asset == "official":
        fetch_official(tasks)
    else:
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(lambda task: fetch(*task), tasks))


if __name__ == "__main__":
    main()
