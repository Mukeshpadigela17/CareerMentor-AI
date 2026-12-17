import argparse, json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from src.careermentor.data import load_jsonl

def overlap_f1(reference, prediction):
    ref = reference.lower().split()
    pred = prediction.lower().split()
    if not ref or not pred:
        return 0.0
    from collections import Counter
    common = sum((Counter(ref) & Counter(pred)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)

def generate(model, tokenizer, instruction, context, max_new_tokens):
    user = instruction + (("\n\nContext:\n" + context) if context else "")
    prompt = (
        "<|im_start|>system\nYou are CareerMentor AI. Be practical, honest, inclusive, "
        "and avoid guaranteeing outcomes.\n<|im_end|>\n"
        f"<|im_start|>user\n{user}\n<|im_end|>\n<|im_start|>assistant\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--base_model", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--output", default="outputs/evaluation.json")
    p.add_argument("--max_examples", type=int, default=100)
    args = p.parse_args()
    rows = load_jsonl(args.data)[:args.max_examples]
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base = AutoModelForCausalLM.from_pretrained(args.base_model, device_map="auto", torch_dtype="auto")
    adapted = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(args.base_model, device_map="auto", torch_dtype="auto"),
        args.adapter
    )
    results = []
    for row in rows:
        base_text = generate(base, tokenizer, row["instruction"], row.get("input", ""), 220)
        adapted_text = generate(adapted, tokenizer, row["instruction"], row.get("input", ""), 220)
        results.append({
            "instruction": row["instruction"], "reference": row["output"],
            "baseline_generation": base_text, "adapted_generation": adapted_text,
            "baseline_token_overlap_f1": overlap_f1(row["output"], base_text),
            "adapted_token_overlap_f1": overlap_f1(row["output"], adapted_text)
        })
    summary = {
        "n": len(results),
        "baseline_mean_token_overlap_f1": sum(x["baseline_token_overlap_f1"] for x in results) / max(1, len(results)),
        "adapted_mean_token_overlap_f1": sum(x["adapted_token_overlap_f1"] for x in results) / max(1, len(results)),
        "metric_warning": "Token overlap is a weak proxy. Add blinded human evaluation for correctness, relevance, actionability, clarity, and safety.",
        "results": results
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k:v for k,v in summary.items() if k != "results"}, indent=2))

if __name__ == "__main__":
    main()
