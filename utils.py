"""Person A — shared data handling and training loop (Q1–3).

Everyone imports from this file, so push working versions early.
"""
import torch
import torch.nn.functional as F

MAX_LEN = 256


def pad_batch(seqs, pad_idx, max_len=MAX_LEN):
    """Q1. Pad a list of integer lists to the same length.

    seqs:    list of lists of ints (one list per sequence)
    pad_idx: index of the '.pad' token (w2i['.pad'])
    returns: LongTensor of size (batch, time), time = min(longest seq, max_len)
    """
    raise NotImplementedError


def batches(x, y, batch_size, pad_idx, shuffle=True):
    """Yield (inputs, labels) tensors: inputs (batch, time) long, labels (batch,) long."""
    raise NotImplementedError


def train(model, x_train, y_train, pad_idx, lr=1e-3, batch_size=64, epochs=1,
          device="cpu"):
    """Train a classifier with Adam + F.cross_entropy. Returns list of losses."""
    raise NotImplementedError


@torch.no_grad()
def evaluate(model, x_val, y_val, pad_idx, batch_size=256, device="cpu"):
    """Return validation accuracy (argmax over the logits vs. labels)."""
    raise NotImplementedError
