
import os, numpy as np, torch, argparse
from torch.utils.data import TensorDataset, DataLoader
from model_lstm import LSTMForecast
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
    model = LSTMForecast(input_dim=1, hidden_dim=args.hidden_dim, num_layers=args.num_layers, output_len=args.output_len).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    best_val = float('inf')
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for xb, yb in tqdm(train_loader, desc=f'Epoch {epoch+1}'):
            xb = xb.to(device); yb = yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            losses.append(loss.item())
        # validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device); yb = yb.to(device)
                pred = model(xb)
                val_losses.append(criterion(pred, yb).item())
        val_loss = float(np.mean(val_losses))
        print(f'Epoch {epoch+1}: train_loss={np.mean(losses):.6f} val_loss={val_loss:.6f}')
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), 'outputs/lstm_best.pth')
    print('Training complete. Best val loss:', best_val)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--hidden_dim', type=int, default=64)
    p.add_argument('--num_layers', type=int, default=2)
    p.add_argument('--output_len', type=int, default=12)
    args = p.parse_args()
    train(args)
