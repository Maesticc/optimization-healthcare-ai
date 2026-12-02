"""Training a bilingual (Indonesian/English) triage model.

- `build_dataset`: turns the Yale emergency-department records into training
  sentences in both languages
- `train`: fine-tunes a multilingual encoder on them and saves a model the app
  and `evaluation/` can load
- `tune_threshold`: picks the model's HIGH alert threshold on ktas-dev and
  saves it next to the model

Raw data, generated data and trained models are not committed; the scripts
rebuild them.
"""
