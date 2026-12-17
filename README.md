# Dataset

`seed_career_guidance.jsonl` contains a tiny set of **illustrative examples** to demonstrate the schema and pipeline. It is not large or diverse enough for meaningful fine-tuning or hackathon evaluation.

## Schema
- `instruction`: user task/question
- `input`: optional context
- `output`: target answer
- `language`: language code
- `category`: task category

## Expand responsibly
Create a substantially larger, balanced dataset using Adaptive Data or a documented original-data process. Cover multiple job families, experience levels, regional contexts, languages, accessibility needs, and safe refusal/uncertainty cases. Have qualified reviewers verify career and technical claims.

Split by source/document or topic before generating variants to reduce leakage. Keep a separate held-out test set. Document source URLs, access dates, licenses/permissions, transformations, reviewer process, and known gaps. Remove personally identifiable information.
