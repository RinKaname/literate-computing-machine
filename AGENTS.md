# AGENTS.md — RinKaname/literate-computing-machine

> Migrated from Google Jules memories for Google Antigravity.

## Architecture & Project Notes

- For machine learning tasks, fetching external data corpora is prohibited to prevent data leakage, but using standard pre-trained language models (like BERT, RoBERTa, DeBERTa) is allowed.
- The agent's execution environment is CPU-only. The user will run GPU-intensive tasks (such as fine-tuning models) if provided with the appropriate scripts (e.g., train.py).
- The user requires all requirements and assumptions to be clarified through questions before creating an execution plan. Autonomous execution should only begin after the plan is set and approved.
- All generated machine learning scripts must enforce reproducible inference by using fixed seeds (for Python's random, NumPy, and PyTorch) and deterministic decoding.
