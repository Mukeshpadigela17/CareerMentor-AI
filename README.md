# CareerMentor AI — Open-Weight Career Guidance Model

A reproducible starter repository for the Adaption theme **Build, Customize & Release Your Model**.

CareerMentor AI is designed to help students and early-career job seekers:
- map skills to entry-level job roles,
- identify skill gaps,
- create practical learning roadmaps,
- prepare for interviews, and
- receive responsible, multilingual-friendly career guidance.

> **Honesty note:** This repository is a runnable project scaffold with a small illustrative seed dataset. It does **not** contain trained model weights or verified performance results. You must create/curate a larger dataset, train the model, run evaluations, and publish the resulting weights before claiming a completed release. Never report placeholder metrics as real results.

## 1. Repository structure

```text
careermentor-ai/
├── data/
│   ├── seed_career_guidance.jsonl
│   └── README.md
├── configs/
│   └── training.yaml
├── src/careermentor/
│   ├── __init__.py
│   ├── data.py
│   ├── train.py
│   ├── evaluate.py
│   └── app.py
├── scripts/
│   ├── validate_dataset.py
│   └── publish_huggingface.py
├── docs/
│   ├── ADAPTION_WORKFLOW.md
│   ├── MODEL_CARD.md
│   └── REPRODUCIBILITY.md
├── tests/
│   └── test_data.py
├── .gitignore
├── requirements.txt
└── README.md
```

## 2. Quick start

Use Python 3.10 or 3.11. A GPU with sufficient memory is recommended for fine-tuning; the exact requirement depends on the base model and quantization setup.

```bash
git clone https://github.com/YOUR-USERNAME/careermentor-ai.git
cd careermentor-ai

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Validate the example dataset:

```bash
python scripts/validate_dataset.py --input data/seed_career_guidance.jsonl
```

The seed dataset is intentionally small and illustrative. Expand it before training. See `data/README.md`.

## 3. Prepare training data

Each JSONL line must contain:

```json
{"instruction":"...","input":"...","output":"...","language":"en","category":"career_guidance"}
```

Use Adaptive Data to transform source documents into reviewed instruction/response examples. Follow `docs/ADAPTION_WORKFLOW.md` and export the resulting dataset as JSONL using this schema.

Do not include private resumes, personal contact details, confidential employer material, or copyrighted source text unless you have the right to use it. Review generated examples for accuracy, bias, safety, and licensing.

## 4. Configure and fine-tune

Edit `configs/training.yaml` to select a base model you are permitted to use and set its exact revision. Check its model license and hardware requirements first.

```bash
python -m src.careermentor.train \
  --data data/processed/train.jsonl \
  --output_dir outputs/careermentor-lora
```

The training script uses supervised fine-tuning with LoRA/PEFT. It saves an adapter, tokenizer, and run metadata. It does not merge the adapter into the base model automatically.

For the hackathon, use AutoScientist as the optimization workflow where available. Record the objective, candidate recipes, selected recipe, and run configuration. The local script is a reproducible fallback/reference implementation; it is not a substitute for documenting actual AutoScientist usage.

## 5. Evaluate against the baseline

Prepare a held-out JSONL file that was not used for training:

```bash
python -m src.careermentor.evaluate \
  --data data/processed/test.jsonl \
  --base_model YOUR_BASE_MODEL_ID \
  --adapter outputs/careermentor-lora \
  --output outputs/evaluation.json
```

The evaluator asks the base model and adapter model the same questions and records generations plus a simple exact-reference token-overlap score. This score is only a rough automatic proxy; it is not a substitute for human review. Include a blinded human rubric for correctness, relevance, actionability, clarity, and safety. Report sample size, confidence/limitations, and all settings.

## 6. Run the demo

```bash
streamlit run src/careermentor/app.py
```

Set `CAREERMENTOR_MODEL` to a local merged model or compatible model directory before running. The demo can also be used in dataset-only preview mode if no model is configured.

## 7. Visualize

Upload your final dataset to Adaption Visualize and explore:
- category and language distribution,
- instruction length and response length,
- duplicate or near-duplicate examples,
- safety/policy coverage,
- train/validation/test balance.

Export charts and describe findings in your submission. Do not invent chart values.

## 8. Publish

### Hugging Face
After training and reviewing the model license, create a model repository and upload the adapter or a properly merged model. Update `docs/MODEL_CARD.md` with actual base model, dataset provenance, training settings, evaluation results, limitations, and license. See:

```bash
python scripts/publish_huggingface.py \
  --model_dir outputs/careermentor-lora \
  --repo_id YOUR-HF-USERNAME/careermentor-ai
```

Set `HF_TOKEN` as an environment variable. Do not commit tokens.

### Kaggle
Publish the model artifact and/or dataset as a Kaggle Model/Dataset using Kaggle's official interface or CLI. Include the same model card, license, version, and reproducibility instructions. The Hugging Face script does not publish to Kaggle.

## 9. Before submission checklist

- [ ] Dataset expanded, source/licensing documented, and reviewed
- [ ] Train/validation/test split created without leakage
- [ ] Adaptive Data workflow documented with evidence
- [ ] AutoScientist objective and chosen recipe documented with evidence
- [ ] Visualize charts exported and interpreted
- [ ] Baseline and adapted model evaluated on the same held-out set
- [ ] Human evaluation and safety checks completed
- [ ] Model card and license completed
- [ ] Open weights uploaded to Hugging Face
- [ ] Open weights uploaded to Kaggle
- [ ] GitHub README, commands, versions, and artifacts checked
- [ ] No secrets, private data, or unsupported claims committed

## 10. Responsible-use boundaries

CareerMentor AI provides general educational guidance, not guaranteed employment outcomes, legal advice, immigration advice, or professional HR decisions. It must not infer protected characteristics or recommend hiring decisions based on sensitive traits. Users should verify current job requirements and consult official sources.

## License

The code in this repository is offered under the MIT License (see `LICENSE`). Dataset and model licensing must be checked separately; a code license does not grant rights to training data or base-model weights.
