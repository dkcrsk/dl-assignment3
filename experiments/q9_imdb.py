import sys, os, csv, time, random, argparse; sys.path.append(".")
import torch
import torch.nn.functional as F
from models import AttentionClassifier
from utils import batches, evaluate, warmup_scheduler
from data_trf import load_imdb

# Q9: 3 transformer blocks + select pooling on IMDb.
# Examples:
#   python experiments/q9_imdb.py --lr 1e-4 3e-4 1e-3              (with position embeddings)
#   python experiments/q9_imdb.py --lr 1e-4 3e-4 1e-3 --no-pos-emb (without position embeddings)
#   python experiments/q9_imdb.py --lr 3e-4 --dropout 0.3 --epochs 10
# Each epoch is appended to results/q9_imdb.csv, so runs can be done in separate sessions.

parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, nargs="+", default=[3e-4], help="one or more learning rates")
parser.add_argument("--batch", type=int, default=64)
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--dropout", type=float, default=0.1)
parser.add_argument("--warmup", type=int, default=300, help="steps of linear learning-rate warmup")
parser.add_argument("--clip", type=float, default=1.0, help="maximum gradient norm")
parser.add_argument("--no-pos-emb", dest="pos_emb", action="store_false", help="turn off position embeddings")
args = parser.parse_args()

DEPTH = 3
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)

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

    for lr in args.lr:
        print(f"imdb / transformer, lr={lr}, pos_emb={args.pos_emb}, dropout={args.dropout}, batch={args.batch}")
        torch.manual_seed(0)
        random.seed(0)
        model = AttentionClassifier(len(i2w), numcls, pool="select", attention="transformer",
                                    depth=DEPTH, dropout=args.dropout, pos_emb=args.pos_emb).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = warmup_scheduler(opt, args.warmup)

        for epoch in range(1, args.epochs + 1):
            model.train()
            start, total, steps = time.time(), 0.0, 0
            for inputs, labels in batches(x_train, y_train, args.batch, pad):
                loss = F.cross_entropy(model(inputs.to(device)), labels.to(device))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                opt.step()
                scheduler.step()
                total += loss.item()
                steps += 1

            acc = evaluate(model, x_val, y_val, pad, device=device)
            seconds = time.time() - start
            writer.writerow(["imdb", DEPTH, "select", args.pos_emb, lr, args.batch, args.dropout,
                             args.warmup, args.clip, epoch, round(total / steps, 4), round(acc, 4),
                             round(seconds)])
            f.flush()
            print(f"  epoch {epoch}: train loss {total / steps:.3f}, val acc {acc:.3f} ({seconds:.0f}s)")