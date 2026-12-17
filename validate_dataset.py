import argparse, json
from collections import Counter
from pathlib import Path
from src.careermentor.data import load_jsonl

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    args = p.parse_args()
    rows = load_jsonl(args.input)
    required = ("instruction", "input", "output")
    duplicates = Counter((r["instruction"].strip().lower(), r["output"].strip().lower()) for r in rows)
    langs = Counter(r.get("language", "unspecified") for r in rows)
    cats = Counter(r.get("category", "unspecified") for r in rows)
    print(json.dumps({
        "examples": len(rows),
        "empty_instruction": sum(not r["instruction"].strip() for r in rows),
        "empty_output": sum(not r["output"].strip() for r in rows),
        "duplicate_pairs": sum(n - 1 for n in duplicates.values() if n > 1),
        "languages": dict(langs), "categories": dict(cats),
        "note": "Automated checks do not establish factual correctness, safety, licensing, or dataset quality."
    }, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
