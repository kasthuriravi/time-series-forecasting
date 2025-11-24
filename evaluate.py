
import numpy as np, torch, os
from sklearn.metrics import mean_squared_error, mean_absolute_error
from src.utils import rmse, mae, mape
import matplotlib.pyplot as plt

def load_npz(path='data/sunspots_windows.npz'):
    d = np.load(path)
    X = d['X'][:,:,None].astype('float32')
    y = d['y'].astype('float32')
    mean = float(d['scaler_mean']); scale = float(d['scaler_scale'])
    return X,y,mean,scale

def evaluate_transformer(model_path='outputs/transformer_best.pth'):
    import torch
    from model_transformer import TimeSeriesTransformer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X,y,mean,scale = load_npz()
    n = len(X)
    val_end = int(n*0.85)
    X_test, y_test = X[val_end:], y[val_end:]
    model = TimeSeriesTransformer(input_dim=1).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    preds = []
    with torch.no_grad():
        for xb in X_test:
            xb_tensor = torch.from_numpy(xb[None]).to(device)
            decoder_input = xb_tensor[:, -y_test.shape[1]:, :].clone()
            if decoder_input.shape[1] < y_test.shape[1]:
                pad = torch.zeros(1, y_test.shape[1] - decoder_input.shape[1], 1).to(device)
                decoder_input = torch.cat([decoder_input, pad], dim=1)
            out = model(xb_tensor, decoder_input).cpu().numpy()
            preds.append(out[0])
    preds = np.array(preds) * scale + mean
    y_true = y_test * scale + mean
    # compute metrics across flattened horizons
    from src.utils import rmse, mae, mape
    print('Transformer RMSE:', rmse(y_true.flatten(), preds.flatten()))
    print('Transformer MAE:', mae(y_true.flatten(), preds.flatten()))
    print('Transformer MAPE:', mape(y_true.flatten(), preds.flatten()))
    # sample plot for first test sample
    plt.figure(figsize=(8,4))
    horizon = y_true.shape[1]
    plt.plot(range(horizon), y_true[0], label='True')
    plt.plot(range(horizon), preds[0], label='Pred')
    plt.legend(); plt.title('Sample prediction (first test sample)')
    plt.savefig('outputs/transformer_sample.png')
    print('Saved sample plot to outputs/transformer_sample.png')

if __name__ == '__main__':
    os.makedirs('outputs', exist_ok=True)
    evaluate_transformer()
