import argparse, json, yaml
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig
from trl import SFTTrainer
from src.careermentor.data import make_dataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--data", default=None)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    model_cfg, train_cfg = cfg["model"], cfg["training"]
    data_path = args.data or cfg["data"]["train_file"]
    output_dir = args.output_dir or train_cfg["output_dir"]
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["name_or_path"], revision=model_cfg["revision"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name_or_path"], revision=model_cfg["revision"],
        torch_dtype="auto", device_map="auto",
        trust_remote_code=model_cfg.get("trust_remote_code", False)
    )
    dataset = make_dataset(data_path)
    peft_config = LoraConfig(
        r=train_cfg["lora_r"], lora_alpha=train_cfg["lora_alpha"],
        lora_dropout=train_cfg["lora_dropout"], bias="none",
        task_type="CAUSAL_LM", target_modules="all-linear"
    )
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        logging_steps=train_cfg["logging_steps"], save_steps=train_cfg["save_steps"],
        warmup_ratio=train_cfg["warmup_ratio"], fp16=train_cfg["fp16"],
        bf16=train_cfg["bf16"], report_to="none",
        seed=train_cfg["seed"], save_total_limit=2
    )
    trainer = SFTTrainer(
        model=model, args=training_args, train_dataset=dataset,
        peft_config=peft_config, processing_class=tokenizer,
        max_seq_length=train_cfg["max_seq_length"]
    )
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    metadata = {
        "base_model": model_cfg["name_or_path"],
        "base_revision": model_cfg["revision"],
        "dataset": data_path,
        "training_config": train_cfg,
        "warning": "Record actual run environment, dataset version, and AutoScientist evidence separately."
    }
    Path(output_dir, "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Adapter and tokenizer saved to {output_dir}")

if __name__ == "__main__":
    main()
