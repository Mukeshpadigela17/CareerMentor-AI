import json
from pathlib import Path
from datasets import Dataset

def load_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
            for key in ("instruction", "input", "output"):
                if key not in row or not isinstance(row[key], str):
                    raise ValueError(f"Line {line_no}: '{key}' must be a string")
            rows.append(row)
    if not rows:
        raise ValueError(f"No examples found in {path}")
    return rows

def to_prompt(example):
    user_text = example["instruction"]
    if example.get("input"):
        user_text += "\n\nContext:\n" + example["input"]
    return {
        "text": (
            "<|im_start|>system\n"
            "You are CareerMentor AI. Give practical, honest, inclusive career guidance. "
            "Do not guarantee jobs or invent credentials. State uncertainty and encourage "
            "verification of current requirements.\n<|im_end|>\n"
            f"<|im_start|>user\n{user_text}\n<|im_end|>\n"
            f"<|im_start|>assistant\n{example['output']}<|im_end|>"
        )
    }

def make_dataset(path):
    rows = load_jsonl(path)
    return Dataset.from_list([to_prompt(row) for row in rows])
