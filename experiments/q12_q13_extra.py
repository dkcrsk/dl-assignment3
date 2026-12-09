"""Extra experiments for the report.
(1) Q13: samples at early checkpoints (0-5000 batches) to show the gradual improvement.
(2) Q12: short learning-rate / batch-size sweep.
Both use the smaller model of Q13 and 5M training characters. Run from the repo root:
    python experiments/q12_q13_extra.py
"""
import csv, math, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_trf import load_toy
from autoregressive import GPT, input_target, lm_loss, validation_bits, generate, random_seed, decode
from torch import nn

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
(train, val), (i2c, c2i) = load_toy(ntrain=5_000_000, final=False)
train, val = train.long(), val.long()
CFG = dict(emb=192, heads=6, depth=4, context=128, dropout=0.1)
VAL_BATCHES = 300
os.makedirs("results", exist_ok=True)


def run(lr, batch_size, num_batches, warmup, checkpoints, seed=0):
    torch.manual_seed(seed)
    model = GPT(len(i2c), **CFG).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    out = []

    def evaluate(step):
        vb = validation_bits(model, val, model.context, 32, VAL_BATCHES, device)
        text = decode(generate(model, random_seed(val), 120, 1.0, model.context), i2c)
        out.append((step, vb, text))
        print(f"  lr={lr} b={batch_size} step {step}: {vb:.4f} bits | {text!r}", flush=True)

    if 0 in checkpoints:
        evaluate(0)
    model.train()
    for step in range(1, num_batches + 1):
        x, y = input_target(train, batch_size, model.context, device)
        loss = lm_loss(model(x), y)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step in checkpoints:
            evaluate(step)
    return out


t0 = time.time()
# (1) Q13 early checkpoints: same settings as Q13 (lr 3e-4, batch 32, warmup 2000)
print("== Q13 early checkpoints", flush=True)
res = run(3e-4, 32, 5000, 2000, {0, 100, 250, 500, 1000, 2000, 5000})
with open("results/q13_early.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["step", "val_bits", "sample"])
    for step, vb, text in res:
        w.writerow([step, round(vb, 4), text])
print(f"done in {time.time() - t0:.0f}s", flush=True)

# (2) Q12 sweep: 2000 batches each, short warmup so the peak learning rate is actually reached
print("== Q12 sweep", flush=True)
rows = []
for lr, bs in [(1e-4, 32), (3e-4, 32), (1e-3, 32), (3e-3, 32), (3e-4, 16), (3e-4, 64)]:
    t = time.time()
    res = run(lr, bs, 2000, 200, {1000, 2000})
    rows.append([lr, bs, round(res[0][1], 4), round(res[1][1], 4), round(time.time() - t)])
    with open("results/q12_tuning.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["lr", "batch_size", "val_bits_1000", "val_bits_2000", "seconds"])
        w.writerows(rows)
print(f"all done in {time.time() - t0:.0f}s", flush=True)
