import sys, os, csv, time, random; sys.path.append(".")
import torch
import torch.nn.functional as F
from models import AttentionClassifier
from utils import batches, evaluate, warmup_scheduler
from data_trf import load_imdb

# Q9: 3 transformer blocks + select pooling (with position embeddings) on IMDb.
# Usage: python experiments/q9_imdb.py            (every learning rate in LRS)
#        python experiments/q9_imdb.py 3e-4       (only the given learning rate(s))
# Each epoch is appended to results/q9_imdb.csv, so runs can be done in separate sessions.

LRS = [1e-4, 3e-4, 1e-3]
BATCH = 64
EPOCHS = 5
DEPTH = 3
DROPOUT = 0.1
WARMUP = 300                 # steps of linear warmup (about one epoch at batch size 64)
CLIP = 1.0                   # maximum gradient norm
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)

lrs = [float(a) for a in sys.argv[1:]] or LRS
(x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)
pad = w2i[".pad"]

os.makedirs("results", exist_ok=True)
path = "results/q9_imdb.csv"
new_file = not os.path.exists(path)
with open(path, "a", newline="") as f:
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["dataset", "depth", "pool", "pos_emb", "lr", "batch", "dropout", "warmup",
                         "clip", "epoch", "train_loss", "val_acc", "seconds"])

    for lr in lrs:
        print(f"imdb / transformer, lr={lr}")
        torch.manual_seed(0)
        random.seed(0)
        model = AttentionClassifier(len(i2w), numcls, pool="select", attention="transformer",
                                    depth=DEPTH, dropout=DROPOUT, pos_emb=True).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = warmup_scheduler(opt, WARMUP)

        for epoch in range(1, EPOCHS + 1):
            model.train()
            start, total, steps = time.time(), 0.0, 0
            for inputs, labels in batches(x_train, y_train, BATCH, pad):
                loss = F.cross_entropy(model(inputs.to(device)), labels.to(device))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                opt.step()
                scheduler.step()
                total += loss.item()
                steps += 1

            acc = evaluate(model, x_val, y_val, pad, device=device)
            seconds = time.time() - start
            writer.writerow(["imdb", DEPTH, "select", True, lr, BATCH, DROPOUT, WARMUP, CLIP,
                             epoch, round(total / steps, 4), round(acc, 4), round(seconds)])
            f.flush()
            print(f"  epoch {epoch}: train loss {total / steps:.3f}, val acc {acc:.3f} ({seconds:.0f}s)")