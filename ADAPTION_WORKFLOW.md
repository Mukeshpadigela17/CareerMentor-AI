# Adaption workflow evidence guide

Use the official Adaption tools and capture real screenshots/exports for your submission.

## Adaptive Data
1. Select source material that you are licensed/authorized to use, or create original examples.
2. Convert it into instruction, optional context, and ideal response records.
3. Define behaviour: practical, respectful, inclusive, uncertainty-aware, and never guaranteeing employment.
4. Define safety/policy rules: no fabricated qualifications; no discriminatory recommendations; no sensitive-trait inference; no private data; defer legal/immigration/financial questions to qualified authoritative sources.
5. Include multilingual examples only when reviewed by fluent speakers.
6. Export JSONL and map fields to the schema in `data/README.md`.
7. Record source provenance, transformations, review status, dataset version, and license.

## AutoScientist
Set an explicit objective, for example: improve groundedness, relevance, actionability, and safety on a held-out career-guidance benchmark without increasing unsupported claims. Compare candidate data/training recipes and save the selected recipe, hyperparameters, run ID, and outputs. Record what was actually run; do not claim AutoScientist use if it was not used.

## Visualize
Inspect language/category balance, example lengths, duplicates, splits, and safety coverage. Export plots and explain what each chart shows. Verify all chart values against the exported dataset.

## Evidence to retain
- Screenshots/exports from Adaptive Data, AutoScientist, and Visualize.
- Versioned dataset and train/validation/test split manifest.
- Base model ID, revision, license, training config, hardware, software versions, seed.
- Evaluation output and human-review rubric/results.
