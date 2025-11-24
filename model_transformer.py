
import math
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = pe.unsqueeze(0)  # (1, max_len, d_model)

    def forward(self, x):
        # x shape (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :].to(x.device)
        return x

class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim=1, d_model=64, nhead=8, num_encoder_layers=3, num_decoder_layers=3, dim_feedforward=128, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        self.transformer = nn.Transformer(d_model, nhead, num_encoder_layers, num_decoder_layers, dim_feedforward, dropout, batch_first=True)
        self.output_proj = nn.Linear(d_model, 1)

    def forward(self, src, tgt):
        # src: (batch, src_len, input_dim), tgt: (batch, tgt_len, input_dim)
        src = self.input_proj(src)
        tgt = self.input_proj(tgt)
        src = self.pos_enc(src)
        tgt = self.pos_enc(tgt)
        # create masks as needed (None for now)
        out = self.transformer(src, tgt)  # (batch, tgt_len, d_model)
        out = self.output_proj(out)  # (batch, tgt_len, 1)
        return out.squeeze(-1)  # (batch, tgt_len)
