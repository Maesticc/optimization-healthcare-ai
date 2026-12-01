"""Core logic for the Smart Triage app, kept separate from the Streamlit UI.

`safety` and `hospitals` are pure Python so they can be unit-tested without
loading PyTorch. `model` wraps the fine-tuned transformer.
"""
