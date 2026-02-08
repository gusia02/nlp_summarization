# nlp_summarization

A small dialogue-to-summary project using extractive TF-IDF baseline, and a fine-tuned FLAN-T5 and BART model for abstractive summarization. Implemented as a Jupyter notebook at `nlp_summarization/code.ipynb`.

## Contents
- `code.ipynb` — main notebook with data preparation, baseline, zero-shot evaluation, fine-tuning and final evaluation.
- `data/` — expected CSV files: `train.csv`, `validation.csv`, `test.csv`.
- `flan-t5-small-finetuned/` — folder for saved checkpoints after training.

## Key features
- Dataset restructuring to group multi-reference human summaries for ROUGE evaluation.
- Extractive baseline using `TfidfVectorizer`.
- Zero-shot evaluation of `google/flan-t5-small`.
- Fine-tuning with `Seq2SeqTrainer` and evaluation using ROUGE metrics.
- Inference using a saved checkpoint.

## Dependencies
Install required packages using pip:
```bash
pip install -r requirements.txt