
import os, numpy as np, torch, argparse
from torch.utils.data import TensorDataset, DataLoader
from model_transformer import TimeSeriesTransformer
from utils import rmse, mae, mape
import torch.nn as nn
from tqdm import tqdm

def load_data(path='data/sunspots_windows.npz'):
    d = np.load(path)
    X = d['X'][:,:,None].astype('float32')  # (N, input_len, 1)
    y = d['y'].astype('float32')  # (N, output_len)
    return X, y

def train(args):
    os.makedirs('outputs', exist_ok=True)
    X,y = load_data()
    n = len(X)
    train_end = int(n*0.7)
    val_end = int(n*0.85)
    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)), batch_size=args.batch_size)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TimeSeriesTransformer(input_dim=1, d_model=args.d_model, nhead=args.nhead, num_encoder_layers=args.enc_layers, num_decoder_layers=args.dec_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    best_val = float('inf')
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for xb, yb in tqdm(train_loader, desc=f'Epoch {epoch+1}'):
            xb = xb.to(device); yb = yb.to(device)
            # prepare decoder input: use last input values repeated or zeros
            decoder_input = xb[:, -args.output_len:, :].clone()
            if decoder_input.shape[1] < args.output_len:
                pad = torch.zeros(xb.size(0), args.output_len - decoder_input.shape[1], xb.size(2)).to(device)
                decoder_input = torch.cat([decoder_input, pad], dim=1)
            pred = model(xb, decoder_input)
            loss = criterion(pred, yb)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            losses.append(loss.item())
        # validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device); yb = yb.to(device)
                decoder_input = xb[:, -args.output_len:, :].clone()
                if decoder_input.shape[1] < args.output_len:
                    pad = torch.zeros(xb.size(0), args.output_len - decoder_input.shape[1], xb.size(2)).to(device)
                    decoder_input = torch.cat([decoder_input, pad], dim=1)
                pred = model(xb, decoder_input)
                val_losses.append(criterion(pred, yb).item())
        val_loss = float(np.mean(val_losses))
        print(f'Epoch {epoch+1}: train_loss={np.mean(losses):.6f} val_loss={val_loss:.6f}')
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), 'outputs/transformer_best.pth')
    print('Training complete. Best val loss:', best_val)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--d_model', type=int, default=64)
    p.add_argument('--nhead', type=int, default=8)
    p.add_argument('--enc_layers', type=int, default=3)
    p.add_argument('--dec_layers', type=int, default=3)
    p.add_argument('--output_len', type=int, default=12)
    args = p.parse_args()
    train(args)
