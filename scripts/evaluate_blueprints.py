"""Generate reports for fixed real products and measure citation integrity."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("products", nargs="+", help="Held-out product ASINs declared before generation")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    evaluations = []
    latencies = []
    with httpx.Client(base_url=args.api, timeout=195) as client:
        health = client.get("/health")
        health.raise_for_status()
        for _ in range(12):
            started = perf_counter()
            response = client.get("/products", params={"limit": 30})
            response.raise_for_status()
            latencies.append((perf_counter() - started) * 1000)
        for product in args.products:
            started = perf_counter()
            response = client.post("/generate-blueprint", json={"product": product})
            response.raise_for_status()
            report = response.json()
            supplied = {row["review_id"]: row for row in report["evidence"]}
            references = []
            for item in report["recommendations"]:
                sentiment = "positive" if item["category"] == "preserve" else "negative"
                for identifier in item["review_ids"]:
                    support = supplied.get(identifier, {}).get("aspects", [])
                    references.append(any(entry["aspect"] == item["aspect"] and entry["sentiment"] == sentiment for entry in support))
            evaluations.append({"product": product, "method": report["method"], "recommendations": len(report["recommendations"]),
                                "citations": len(references), "matching_citations": sum(references),
                                "latency_seconds": round(perf_counter() - started, 3)})
            (args.out / f"{product}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ordered = sorted(latencies)
    summary = {"api_health": health.json(), "products": evaluations,
               "product_list_latency_ms": {"median": round((ordered[5] + ordered[6]) / 2, 2), "p95_nearest_rank": round(ordered[11], 2)}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
