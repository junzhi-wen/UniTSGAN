import math

import torch
from torch import Tensor, nn
from torch.nn import BatchNorm1d, Dropout, Linear, MultiheadAttention, TransformerEncoderLayer
from torch.nn import functional as F


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    raise ValueError(f"Unsupported activation: {activation}")


class FixedPositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=1024, scale_factor=1.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", scale_factor * pe.unsqueeze(0).transpose(0, 1))

    def forward(self, x):
        return self.dropout(x + self.pe[: x.size(0), :])


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=1024):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe = nn.Parameter(torch.empty(max_len, 1, d_model))
        nn.init.uniform_(self.pe, -0.02, 0.02)

    def forward(self, x):
        return self.dropout(x + self.pe[: x.size(0), :])


def get_pos_encoder(pos_encoding):
    if pos_encoding == "learnable":
        return LearnablePositionalEncoding
    if pos_encoding == "fixed":
        return FixedPositionalEncoding
    raise NotImplementedError(f"Unsupported positional encoding: {pos_encoding}")


class TransformerBatchNormEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"):
        super().__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = Linear(d_model, dim_feedforward)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model)
        self.norm1 = BatchNorm1d(d_model, eps=1e-5)
        self.norm2 = BatchNorm1d(d_model, eps=1e-5)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.activation = _get_activation_fn(activation)

    def forward(
        self,
        src: Tensor,
        src_mask=None,
        src_key_padding_mask=None,
        **kwargs,
    ) -> Tensor:
        src2 = self.self_attn(src, src, src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src.permute(1, 2, 0)).permute(2, 0, 1)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src.permute(1, 2, 0)).permute(2, 0, 1)
        return src


class Generator(nn.Module):
    def __init__(
        self,
        feat_dim,
        max_len,
        d_model,
        n_heads,
        num_layers,
        dim_feedforward,
        dropout=0.1,
        pos_encoding="fixed",
        activation="gelu",
        norm="BatchNorm",
        freeze=False,
    ):
        super().__init__()
        self.max_len = max_len
        self.feat_dim = feat_dim
        self.d_model = d_model
        self.project_inp = nn.Linear(feat_dim, d_model)
        self.pos_enc = get_pos_encoder(pos_encoding)(d_model, dropout=dropout * (1.0 - freeze), max_len=max_len)
        if norm == "LayerNorm":
            encoder_layer = TransformerEncoderLayer(
                d_model, n_heads, dim_feedforward, dropout * (1.0 - freeze), activation=activation
            )
        else:
            encoder_layer = TransformerBatchNormEncoderLayer(
                d_model, n_heads, dim_feedforward, dropout * (1.0 - freeze), activation=activation
            )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.output_layer = nn.Linear(d_model, feat_dim)
        self.act = _get_activation_fn(activation)
        self.dropout1 = nn.Dropout(dropout)

    def forward(self, x):
        inp = x.permute(1, 0, 2)
        inp = self.project_inp(inp) * math.sqrt(self.d_model)
        inp = self.pos_enc(inp)
        output = self.transformer_encoder(inp)
        output = self.act(output).permute(1, 0, 2)
        output = self.dropout1(output)
        return self.output_layer(output)

    def generate(self, num_samples, device=None):
        device = device or next(self.parameters()).device
        noise = torch.randn(num_samples, self.max_len, self.feat_dim, device=device)
        return self(noise)


class TwoOutputDiscriminator(nn.Module):
    def __init__(
        self,
        feat_dim,
        max_len,
        d_model,
        n_heads,
        num_layers,
        dim_feedforward,
        dropout=0.1,
        pos_encoding="fixed",
        activation="gelu",
        norm="BatchNorm",
        hidden_dim=128,
        freeze=False,
    ):
        super().__init__()
        self.max_len = max_len
        self.d_model = d_model
        self.project_inp = nn.Linear(feat_dim, d_model)
        self.pos_enc = get_pos_encoder(pos_encoding)(d_model, dropout=dropout * (1.0 - freeze), max_len=max_len)
        if norm == "LayerNorm":
            encoder_layer = TransformerEncoderLayer(
                d_model, n_heads, dim_feedforward, dropout * (1.0 - freeze), activation=activation
            )
        else:
            encoder_layer = TransformerBatchNormEncoderLayer(
                d_model, n_heads, dim_feedforward, dropout * (1.0 - freeze), activation=activation
            )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.act = _get_activation_fn(activation)
        self.dropout1 = nn.Dropout(dropout)
        self.shared_proj = nn.Linear(d_model * max_len, hidden_dim)
        self.real_fake_head = nn.Linear(hidden_dim, 1)
        self.classifier_head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        inp = x.permute(1, 0, 2)
        inp = self.project_inp(inp) * math.sqrt(self.d_model)
        inp = self.pos_enc(inp)
        output = self.transformer_encoder(inp)
        output = self.act(output).permute(1, 0, 2)
        output = self.dropout1(output)
        flat = output.reshape(output.shape[0], -1)
        shared = self.shared_proj(flat)
        return self.real_fake_head(shared), self.classifier_head(shared)


class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])
