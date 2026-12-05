
import torch
from torch import nn
import torch.nn.functional as F
import math


class Baseline(nn.Module):
    #Q2-3

    def __init__(self, vocab_size, numcls, emb=300, pool="mean"):
        super().__init__()
        self.pool = pool
        self.embedding = nn.Embedding(vocab_size, emb)
        self.linear = nn.Linear(emb, numcls)

    def forward(self, x):                  
        x = self.embedding(x)              
        if self.pool == "mean":
            x = x.mean(dim=1)              
        elif self.pool == "max":
            x = x.max(dim=1).values       
        elif self.pool == "select":
            x = x[:, 0, :]                 
        return self.linear(x)


def simple_self_attention(x):
    # x: (batch, time, emb)
    raw_weights = torch.bmm(x, x.transpose(1, 2))   # (batch, time, time)
    weights = F.softmax(raw_weights, dim=2)         
    return torch.bmm(weights, x)                    # (batch, time, emb)


class SelfAttention(nn.Module):
    #Q6 (causal=True is used in Q11)

    def __init__(self, emb, heads=6, causal=False):
        super().__init__()
        assert emb % heads == 0, "emb must be divisible by heads"
        self.heads = heads
        self.causal = causal
        self.tokeys = nn.Linear(emb, emb, bias=False)
        self.toqueries = nn.Linear(emb, emb, bias=False)
        self.tovalues = nn.Linear(emb, emb, bias=False)
        self.unifyheads = nn.Linear(emb, emb)

    def forward(self, x):                                   # (batch, time, emb)
        b, t, e = x.size()
        h = self.heads
        s = e // h                                          # per-head embedding size

        # split emb into h heads of size s, then move heads next to batch
        keys = self.tokeys(x).view(b, t, h, s).transpose(1, 2)        # (b, h, t, s)
        queries = self.toqueries(x).view(b, t, h, s).transpose(1, 2)  # (b, h, t, s)
        values = self.tovalues(x).view(b, t, h, s).transpose(1, 2)    # (b, h, t, s)

        raw_weights = torch.matmul(queries, keys.transpose(-2, -1)) / math.sqrt(s)  # (b, h, t, t)
        if self.causal:                                     # no attention to later positions
            i, j = torch.triu_indices(t, t, offset=1, device=x.device)
            raw_weights[..., i, j] = float("-inf")
        weights = F.softmax(raw_weights, dim=-1)            # each row sums to 1

        out = torch.matmul(weights, values)                 # (b, h, t, s)
        out = out.transpose(1, 2).contiguous().view(b, t, e)  # (b, t, emb)
        return self.unifyheads(out)


class TransformerBlock(nn.Module):
    #Q9 (causal=True is used in Q11)

    def __init__(self, emb, heads=6, ff_mult=4, dropout=0.1, causal=False):
        super().__init__()
        self.attention = SelfAttention(emb, heads=heads, causal=causal)
        self.norm1 = nn.LayerNorm(emb)
        self.norm2 = nn.LayerNorm(emb)
        self.ff = nn.Sequential(
            nn.Linear(emb, ff_mult * emb),
            nn.ReLU(),
            nn.Linear(ff_mult * emb, emb),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                                   # (batch, time, emb)
        x = self.norm1(self.attention(x) + x)               # attention + residual, then layer norm
        x = self.dropout(x)
        x = self.norm2(self.ff(x) + x)                      # feedforward + residual, then layer norm
        x = self.dropout(x)
        return x                                            # (batch, time, emb)

class Embeddings(nn.Module):
    #Q8: token embedding + optional position embedding (also used by GPT in Q11)

    def __init__(self, vocab_size, emb, max_len=256, pos_emb=True):
        super().__init__()
        self.max_len = max_len
        self.tokens = nn.Embedding(vocab_size, emb)
        self.positions = nn.Embedding(max_len, emb) if pos_emb else None

    def forward(self, x):                                   # (batch, time) long
        t = x.size(1)
        assert t <= self.max_len, f"sequence length {t} exceeds max_len {self.max_len}"
        x = self.tokens(x)                                  # (batch, time, emb)
        if self.positions is not None:
            positions = self.positions(torch.arange(t, device=x.device))  # (time, emb)
            x = x + positions[None, :, :]                   # same positions for every instance
        return x

def global_pool(x, pool):
    # x: (batch, time, emb) -> (batch, emb)
    if pool == "mean":
        return x.mean(dim=1)
    if pool == "max":
        return x.max(dim=1).values
    if pool == "select":
        return x[:, 0, :]
    raise ValueError(f"unknown pool: {pool}")


class AttentionClassifier(nn.Module):
    #Q4-9

    def __init__(self, vocab_size, numcls, emb=300, pool="select",
                 attention="simple", heads=6, depth=1, max_len=256, pos_emb=False, dropout=0.1):
        super().__init__()
        self.pool = pool
        self.attention = attention
        self.max_len = max_len
        self.embedding = Embeddings(vocab_size, emb, max_len=max_len, pos_emb=pos_emb)
        if attention == "full":
            self.self_attention = SelfAttention(emb, heads=heads)
        elif attention == "transformer":
            self.blocks = nn.Sequential(
                *[TransformerBlock(emb, heads=heads, dropout=dropout) for _ in range(depth)])
        self.linear = nn.Linear(emb, numcls)

    def forward(self, x):                      # (batch, time) long
        x = x[:, :self.max_len]                # cut to at most max_len tokens
        x = self.embedding(x)                  # (batch, time, emb)
        if self.attention == "simple":
            x = simple_self_attention(x)       # (batch, time, emb)
        elif self.attention == "full":
            x = self.self_attention(x)         # (batch, time, emb)
        elif self.attention == "transformer":
            x = self.blocks(x)                 # (batch, time, emb)
        x = global_pool(x, self.pool)          # (batch, emb)
        return self.linear(x)                  # (batch, numcls)
    