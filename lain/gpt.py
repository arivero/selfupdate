"""A scratch-trained, window-local GPT using Selfupdate's PyTorch stack."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp_in = nn.Linear(width, 4 * width, bias=False)
        self.mlp_out = nn.Linear(4 * width, width, bias=False)

    def forward(self, x):
        batch, positions, width = x.shape
        qkv = self.qkv(self.attention_norm(x))
        qkv = qkv.reshape(batch, positions, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attention_out(attention.transpose(1, 2).reshape(batch, positions, width))
        return x + self.mlp_out(F.gelu(self.mlp_in(self.mlp_norm(x)), approximate="tanh"))


class GPT(nn.Module):
    def __init__(self, vocab_size, context, width, layers):
        super().__init__()
        self.heads = max(1, width // 32)
        if width % self.heads:
            raise ValueError(f"Width {width} must be divisible by {self.heads} attention heads")
        self.tokens = nn.Embedding(vocab_size, width)
        self.positions = nn.Embedding(context, width)
        self.blocks = nn.ModuleList(Block(width, self.heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        for block in self.blocks:
            nn.init.normal_(block.attention_out.weight, std=0.02 / math.sqrt(2 * layers))
            nn.init.normal_(block.mlp_out.weight, std=0.02 / math.sqrt(2 * layers))

    def forward(self, windows, ends):
        # Every window starts its positional indices at zero. Initial short
        # prefixes are padded on the right, past the last supervised position.
        positions = torch.arange(windows.shape[1], device=windows.device)
        x = self.tokens(windows) + self.positions(positions)
        for block in self.blocks:
            x = block(x)
        last = x[torch.arange(windows.shape[0], device=x.device), ends]
        return F.linear(self.norm(last), self.tokens.weight)


def window_dataset(sequence, context, device):
    windows, ends = [], []
    for i in range(1, len(sequence)):
        prefix = sequence[max(0, i - context):i]
        windows.append(prefix + [0] * (context - len(prefix)))
        ends.append(len(prefix) - 1)
    return tuple(torch.tensor(values, device=device) for values in (windows, ends, sequence[1:]))


def prediction_metrics(logits, targets):
    # log(1 + sum(exp(other - gold))) stays measurable as PPL approaches 1.
    margins = logits.double() - logits.gather(1, targets[:, None]).double()
    margins.scatter_(1, targets[:, None], -torch.inf)
    return F.softplus(margins.logsumexp(dim=1)), -margins.amax(dim=1)
