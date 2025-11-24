
# Advanced Time Series Forecasting with Transformers

This repository is a **GitHub-ready** project that implements the Cultus Skills Center assignment:
**Advanced Time Series Forecasting with Deep Learning and Attention Mechanisms**.

It contains a complete starter implementation that satisfies the requirements shown in the provided screenshots:
- data preprocessing (scaling, stationarity checks, sliding windows)
- Transformer encoder-decoder forecasting model (PyTorch)
- LSTM baseline model (PyTorch)
- ARIMA benchmarking script (statsmodels)
- Training scripts with hyperparameter options and early stopping
- Evaluation metrics (RMSE, MAE, MAPE) and comparison
- Visualization scripts for predictions and attention weights
- A written report template (Markdown) summarizing preprocessing, architecture, and tuning strategy

## How to use

1. Create a Python environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate    # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

2. Run data download & preprocess (uses `statsmodels` built-in datasets by default):
```bash
python scripts/download_and_preprocess.py --dataset sunspots
```

3. Train Transformer model (example):
```bash
python src/train_transformer.py --epochs 50 --batch_size 64
```

4. Train baseline LSTM model:
```bash
python src/train_lstm.py --epochs 50 --batch_size 64
```

5. Run benchmarking & evaluation:
```bash
python src/evaluate.py --model_path outputs/transformer_best.pth
```

All outputs (models, plots, metrics) will be saved in `outputs/` by default.

## Files included

- `README.md` - this file
- `project_requirements.md` - extracted project text from screenshots (summary)
- `requirements.txt` - Python dependencies
- `scripts/download_and_preprocess.py` - downloads and builds dataset windows
- `src/` - model and training scripts
- `images/` - screenshots you provided
- `data/` - for datasets (empty; script will populate)
- `outputs/` - created at runtime with models/plots/metrics

---
