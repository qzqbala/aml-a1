# AML Take-home Assignment 1 — GTSRB

Variant: last four digits `2806` → a=2, b=8, c=0, d=6, s=2806, H=160 (set in `aml/__init__.py`).

## Layout
- `aml/layers.py` — Param, FullyConnected, ReLU, Dropout, BatchNorm1d, softmax CE, L2
- `aml/model.py` — Sequential model, B1 architecture
- `aml/optim.py` — SGD+momentum, Adam, LR schedules
- `aml/gradcheck.py` — central-difference gradient checks
- `aml/data.py` — GTSRB loading, 32×32 cache, track split vs random split
- `aml/trainer.py` — training loop, CSV experiment log (`logs/experiments.csv`)
- `tests/` — gradient checks and overfit test

## Run
```
pip install -r requirements.txt
python -m tests.test_gradients
python -m tests.test_overfit
python run_b1.py
```
