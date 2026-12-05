import sys; sys.path.append(".")
import torch
from torch import nn
from models import Embeddings, AttentionClassifier
from utils import batches
from data_trf import load_xor

torch.manual_seed(0)
vocab, emb = 10, 300
x = torch.tensor([[4, 4, 5], [5, 4, 4]])           # (batch=2, time=3)

# output size
embed = Embeddings(vocab, emb, max_len=8)
y = embed(x)
assert y.shape == (2, 3, emb)

# the same word gets a different vector at a different position
assert not torch.allclose(y[0, 0], y[0, 1])         # word 4 at positions 0 and 1

# position vectors are the same for every instance in the batch
assert torch.allclose(y[0, 1], y[1, 1])             # word 4 at position 1 in both instances

# without position embeddings, the position does not matter
plain = Embeddings(vocab, emb, max_len=8, pos_emb=False)
y = plain(x)
assert torch.allclose(y[0, 0], y[0, 1])

# without position embeddings, the weights match a plain nn.Embedding (Q4-Q7 results stay reproducible)
torch.manual_seed(0); a = nn.Embedding(vocab, emb)
torch.manual_seed(0); b = Embeddings(vocab, emb, pos_emb=False)
assert torch.equal(a.weight, b.tokens.weight)

# sequences longer than max_len are refused
try:
    embed(torch.zeros(1, 9, dtype=torch.long))
    raise AssertionError("expected an error for a too long sequence")
except AssertionError as e:
    assert "exceeds max_len" in str(e)

# full model on xor, with simple and full attention
(x_train, y_train), _, (i2w, w2i), numcls = load_xor()
inputs, labels = next(batches(x_train, y_train, 32, w2i[".pad"]))
for attention in ["simple", "full"]:
    model = AttentionClassifier(len(i2w), numcls, pool="select", attention=attention, pos_emb=True)
    assert model(inputs).shape == (32, numcls)
print("All tests passed")