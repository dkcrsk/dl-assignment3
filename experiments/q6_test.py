import sys; sys.path.append(".")
import math
import torch
import torch.nn.functional as F
from models import SelfAttention, AttentionClassifier
from utils import batches
from data_trf import load_imdb_synth

torch.manual_seed(0)
b, t, emb, heads = 4, 7, 300, 6
x = torch.randn(b, t, emb)
attention = SelfAttention(emb, heads=heads)

# output has the same size as the input
y = attention(x)
assert y.shape == (b, t, emb)

# compare with a slow version that loops over the heads
s = emb // heads
k, q, v = attention.tokeys(x), attention.toqueries(x), attention.tovalues(x)
outs = []
for head in range(heads):
    part = slice(head * s, (head + 1) * s)
    w = torch.bmm(q[:, :, part], k[:, :, part].transpose(1, 2)) / math.sqrt(s)
    outs.append(torch.bmm(F.softmax(w, dim=2), v[:, :, part]))
y_loop = attention.unifyheads(torch.cat(outs, dim=2))
assert torch.allclose(y, y_loop, atol=1e-5)

# works for any sequence length
for length in [1, 2, 256]:
    assert attention(torch.randn(2, length, emb)).shape == (2, length, emb)

# causal: changing the last token must not change earlier outputs
causal = SelfAttention(emb, heads=heads, causal=True)
x2 = x.clone()
x2[:, -1, :] = torch.randn(b, emb)
y1, y2 = causal(x), causal(x2)
assert torch.allclose(y1[:, :-1], y2[:, :-1], atol=1e-6)
assert not torch.allclose(y1[:, -1], y2[:, -1])

# full model on synth
(x_train, y_train), _, (i2w, w2i), numcls = load_imdb_synth()
inputs, labels = next(batches(x_train, y_train, 32, w2i[".pad"]))
model = AttentionClassifier(vocab_size=len(i2w), numcls=numcls, pool="select", attention="full")
assert model(inputs).shape == (32, numcls)
print("All tests passed")