import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Download a Chinese news dataset and export to JSONL.")
    parser.add_argument("--dataset", default="shaowenchen/news_zh", help="HuggingFace dataset name")
    parser.add_argument("--split", default="train", help="Split name")
    parser.add_argument("--limit", type=int, default=100000, help="Number of rows to export")
    parser.add_argument("--out", default="data_big/news_zh.jsonl", help="Output JSONL path")
    args = parser.parse_args()

    from datasets import load_dataset  # lazy import

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {args.dataset} split={args.split}")
    ds = load_dataset(args.dataset, split=args.split, streaming=True)

    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for row in ds:
            # news_zh fields: news_id, keywords, desc, title, source, time, content
            title = (row.get("title") or "").strip()
            content = (row.get("content") or "").strip()
            if not content:
                continue

            text = f"{title}\n\n{content}" if title else content
            rec = {
                "name": str(row.get("news_id") or title or f"news_{n}"),
                "text": text,
                "source": row.get("source") or "news_zh",
                "time": row.get("time"),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            if n >= args.limit:
                break

            if n % 5000 == 0:
                print(f"Exported {n} rows...")

    print(f"Done. Exported {n} rows to {out_path}")


if __name__ == "__main__":
    main()

