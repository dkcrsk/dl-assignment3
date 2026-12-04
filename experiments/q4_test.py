import sys; sys.path.append(".")
import torch
from models import AttentionClassifier, simple_self_attention
from utils import batches
from data_trf import load_imdb_synth

# attention on a small random batch
x = torch.randn(4, 7, 300)                      # (batch, time, emb)
raw = torch.bmm(x, x.transpose(1, 2))
assert raw.shape == (4, 7, 7)                   # weight matrix is (batch, time, time)
assert simple_self_attention(x).shape == x.shape

# softmax rows sum to 1
w = torch.softmax(raw, dim=2)
assert torch.allclose(w.sum(dim=2), torch.ones(4, 7))

# full model on synth
(x_train, y_train), _, (i2w, w2i), numcls = load_imdb_synth()
inputs, labels = next(batches(x_train, y_train, 32, w2i[".pad"]))
model = AttentionClassifier(vocab_size=len(i2w), numcls=numcls, pool="max", attention="simple")
out = model(inputs)
print("synth batch", inputs.shape, "->", out.shape)
assert out.shape == (32, numcls)

# sequences longer than 256 are cut inside the model
long_inputs = torch.randint(0, len(i2w), (2, 300))
assert model(long_inputs).shape == (2, numcls)
print("All tests passed")