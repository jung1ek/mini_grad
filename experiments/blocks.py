from typing import Callable

import minigrad
from minigrad import Tensor
from minigrad import nn


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(Tensor.ones(d_model))
        self.bias = nn.Parameter(Tensor.zeros(d_model))

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True)
        return (x - mean) / (var + self.eps).sqrt() * self.weight + self.bias


class PositionalFFN(nn.Module):

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.l1 = nn.Linear(d_model, d_ff)
        self.l2 = nn.Linear(d_ff, d_model)
        self.dropout = dropout

    def forward(self, x):
        return self.l2(self.l1(x).gelu().dropout(self.dropout))


class SublayerConnection(nn.Module):

    def __init__(self, d_model):
        super().__init__()
        self.ln = LayerNorm(d_model)

    def forward(self, x: Tensor, sub: Callable):
        return x + sub(self.ln(x))


class DecoderLayer(nn.Module):

    def __init__(
        self, d_model, attention_block: nn.MultiHeadAttention, ffn_block: nn.Module
    ):
        super().__init__()
        self.attn = attention_block
        self.ffn = ffn_block

        self.sl = nn.ModuleList(
            [SublayerConnection(d_model), SublayerConnection(d_model)]
        )

    def forward(self, x: Tensor, mask: Tensor):
        x = self.sl[0](x, lambda x: self.attn(x, x, x, mask))
        x = self.sl[1](x, lambda x: self.ffn(x))
        return x


class PositionalEmbedding(nn.Module):

    def __init__(self, d_model, max_len=1024):
        super().__init__()
        self.embedding = nn.Parameter(Tensor.randn(max_len, d_model))

    def forward(self, seq_len):
        return self.embedding[:seq_len, :]
