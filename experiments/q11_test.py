import sys; sys.path.append(".")
import torch
from data_trf import load_toy
from autoregressive import sample_batch, input_target, GPT, lm_loss, is_grammatical

# Q10/Q11 sanity checks: batch shapes, shift, causal mask, loss at initialisation.
(train, val), (i2c, c2i) = load_toy(final=False)
torch.manual_seed(0)

b = sample_batch(train, 4, 9)
assert b.shape == (4, 9) and b.dtype == torch.long
x, y = input_target(train, 4, 8)
assert torch.equal(x[:, 1:], y[:, :-1]), "target must be the input shifted one to the left"
print("batch ok:", repr("".join(i2c[c] for c in x[0].tolist())), "->", repr("".join(i2c[c] for c in y[0].tolist())))

model = GPT(len(i2c), emb=60, heads=6, depth=2, context=20).eval()
x = sample_batch(val, 1, 20)
x2 = x.clone(); x2[0, 10] = (x2[0, 10] + 1) % len(i2c)
a, c = model(x), model(x2)
assert a.shape == (1, 20, len(i2c))
assert torch.allclose(a[0, :10], c[0, :10], atol=1e-6), "positions before 10 must not see token 10"
assert not torch.allclose(a[0, 10:], c[0, 10:]), "positions from 10 on should see token 10"
print("causal mask ok")

x, y = input_target(train, 8, 20)
print(f"loss at init: {lm_loss(model(x), y).item() / torch.log(torch.tensor(2.)).item():.3f} bits "
      f"(uniform = {torch.log2(torch.tensor(float(len(i2c)))).item():.3f})")

assert is_grammatical("the short man goes ( for the gorgeous bear )")
assert is_grammatical("a willowy businesswoman hiked while a businesswoman walked to the willowy bunny quickly")
assert not is_grammatical("the man the walks")
print("grammar checker ok")
