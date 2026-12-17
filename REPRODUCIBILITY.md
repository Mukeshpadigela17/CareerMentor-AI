# Reproducibility record

Complete this file for each release.

| Item | Value |
|---|---|
| Git commit | FILL IN |
| Dataset version/hash | FILL IN |
| Base model and revision | FILL IN |
| Base model license | FILL IN |
| Python version | FILL IN |
| PyTorch / Transformers / TRL / PEFT versions | FILL IN |
| Hardware (GPU/VRAM) | FILL IN |
| Random seed | 42 (or record actual) |
| Training command/config | FILL IN |
| AutoScientist run/recipe | FILL IN |
| Evaluation split/hash | FILL IN |
| Evaluation command | FILL IN |
| Hugging Face release URL/version | FILL IN |
| Kaggle release URL/version | FILL IN |

## Reproduction commands

```bash
pip install -r requirements.txt
python scripts/validate_dataset.py --input data/processed/train.jsonl
python -m src.careermentor.train --config configs/training.yaml
python -m src.careermentor.evaluate --data data/processed/test.jsonl \
  --base_model YOUR_BASE_MODEL_ID --adapter outputs/careermentor-lora
```

Training may be nondeterministic across hardware and library versions. Record deviations and do not promise bit-for-bit identical output unless verified.
