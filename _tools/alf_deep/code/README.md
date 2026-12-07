# ALF deep dive: runnable examples

Practice copies of the code in the four deep-dive guides. Every line carries a comment.

| File | Guide | What it shows | Run |
|---|---|---|---|
| `ekf_toy.py` | 1 Models | EKF updating a small network's weights; the learning gate | `python ekf_toy.py` |
| `rf_forecast.py` | 1 Models | Day-ahead random forest vs a seasonal-naive baseline | `python rf_forecast.py` |
| `alf_api.py`, `test_alf_api.py` | 3 FastAPI | An ALF-style FastAPI service and seven tests | `pytest -q test_alf_api.py` |
| `train_register.py`, `serve_mlflow.py` | 4 General | Train, register, promote by alias; serve the champion | see below |

```bash
pip install -r requirements.txt
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db     # a local registry in this folder
python train_register.py                           # run twice: the second version is promoted only if better
fastapi dev serve_mlflow.py                        # then open http://127.0.0.1:8000/docs
```

Expected results: EKF toy flags 30 of 30 leak readings with 0 false flags; random forest MAE 2.54 vs 3.39 m3/h
for the baseline; 7 API tests pass; the MLflow service reports the champion's version in every response.
