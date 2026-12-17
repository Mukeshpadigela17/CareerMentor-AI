from src.careermentor.data import load_jsonl, to_prompt

def test_seed_dataset_loads():
    rows = load_jsonl("data/seed_career_guidance.jsonl")
    assert len(rows) >= 1
    assert all(row["instruction"] and row["output"] for row in rows)

def test_prompt_contains_instruction_and_answer():
    row = {"instruction": "Suggest a role", "input": "Python", "output": "Try data roles."}
    text = to_prompt(row)["text"]
    assert "Suggest a role" in text
    assert "Try data roles." in text
