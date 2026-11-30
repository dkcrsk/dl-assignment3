"""Person C — GPT-style character model (Q10–14).

Uses TransformerBlock(causal=True) from models.py once Person B has it;
until then, test the pipeline with a dummy model (embedding -> linear).
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributions as dist


def sample_batch(data, batch_size, length):
    """Q10. data: 1D long tensor. Returns (batch_size, length) long tensor of random slices.
    Call with length L+1, then input = b[:, :-1], target = b[:, 1:]."""
    raise NotImplementedError


class GPT(nn.Module):
    """Q11: token emb + position emb -> causal transformer blocks -> linear to vocab.
    No global pool: returns logits of size (batch, time, vocab)."""

    def __init__(self, vocab_size, emb=300, heads=6, depth=6, context=256, dropout=0.1):
        super().__init__()
        ...

    def forward(self, x):          # (batch, time) -> (batch, time, vocab)
        ...


@torch.no_grad()
def validation_bits(model, data, context=256, batch_size=32, num_batches=1000, device="cpu"):
    """Q12: average -log2 p(target) of the LAST token only, over num_batches random slices."""
    raise NotImplementedError


def sample(lnprobs, temperature=1.0):
    """Given in the assignment: sample an index from logits."""
    if temperature == 0.0:
        return lnprobs.argmax()
    p = F.softmax(lnprobs / temperature, dim=0)
    return dist.Categorical(p).sample()


@torch.no_grad()
def generate(model, seed, length=200, temperature=1.0, context=256):
    """Q13: seed is a 1D long tensor of S=16 chars. Repeatedly predict the next char
    from the last position and append it. Returns the full 1D sequence."""
    raise NotImplementedError
