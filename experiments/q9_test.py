import sys; sys.path.append(".")
import torch
from models import TransformerBlock, AttentionClassifier
from utils import batches, warmup_scheduler
from data_trf import load_imdb_synth

torch.manual_seed(0)
b, t, emb = 4, 7, 300
x = torch.randn(b, t, emb)

# a block keeps the size, so blocks can be stacked
block = TransformerBlock(emb, heads=6, dropout=0.1)
assert block(x).shape == (b, t, emb)
stack = torch.nn.Sequential(*[TransformerBlock(emb) for _ in range(3)])
assert stack(x).shape == (b, t, emb)

# dropout is active in training and off in evaluation
block.train()
assert not torch.allclose(block(x), block(x))
block.eval()
assert torch.allclose(block(x), block(x))

# the feedforward works on each position separately: changing one token changes only that
# position when attention is removed from the picture
y1 = block.ff(x)
x2 = x.clone(); x2[:, 3] = torch.randn(b, emb)
y2 = block.ff(x2)
assert torch.allclose(y1[:, :3], y2[:, :3]) and torch.allclose(y1[:, 4:], y2[:, 4:])

# causal block: changing the last token does not change earlier outputs
causal = TransformerBlock(emb, causal=True).eval()
x3 = x.clone(); x3[:, -1] = torch.randn(b, emb)
assert torch.allclose(causal(x)[:, :-1], causal(x3)[:, :-1], atol=1e-5)

# warmup: the learning rate grows linearly to its full value, then stays there
p = torch.nn.Parameter(torch.zeros(1))
opt = torch.optim.Adam([p], lr=1e-3)
sched = warmup_scheduler(opt, warmup_steps=4)
rates = []
for _ in range(6):
    rates.append(opt.param_groups[0]["lr"])
    opt.step(); sched.step()
assert [round(r, 6) for r in rates] == [0.00025, 0.0005, 0.00075, 0.001, 0.001, 0.001]

# full model: 3 blocks, select pooling, position embeddings
(x_train, y_train), _, (i2w, w2i), numcls = load_imdb_synth()
inputs, labels = next(batches(x_train, y_train, 32, w2i[".pad"]))
model = AttentionClassifier(len(i2w), numcls, pool="select", attention="transformer",
                            depth=3, pos_emb=True)
assert model(inputs).shape == (32, numcls)
assert len(model.blocks) == 3
print("All tests passed")