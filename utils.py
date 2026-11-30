"""Person A — shared data handling and training loop (Q1–3).

Everyone imports from this file, so push working versions early.
"""
import torch
import random
import torch.nn.functional as F

MAX_LEN = 256

#q1
def pad_batch(seqs, pad_idx, max_len=MAX_LEN):

    seqs = [seq[:max_len] for seq in seqs]
    longest = max(len(seq) for seq in seqs)
    padded = [seq + [pad_idx] * (longest - len(seq)) for seq in seqs]

    return torch.tensor(padded, dtype=torch.long)



def batches(x, y, batch_size, pad_idx, shuffle=True):
    
    starts = list(range(0, len(x), batch_size))
    if shuffle:
        random.shuffle(starts)

    for i in starts:
        inputs = pad_batch(x[i:i + batch_size], pad_idx)
        labels = torch.tensor(y[i:i + batch_size], dtype=torch.long)
        yield inputs, labels


def train(model, x_train, y_train, pad_idx, lr=1e-3, batch_size=64, epochs=1,
          device="cpu"):
    """Train a classifier with Adam + F.cross_entropy. Returns list of losses."""
    raise NotImplementedError


@torch.no_grad()
def evaluate(model, x_val, y_val, pad_idx, batch_size=256, device="cpu"):
    """Return validation accuracy (argmax over the logits vs. labels)."""
    raise NotImplementedError
