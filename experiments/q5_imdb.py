import sys, os, csv, random; sys.path.append(".")
import torch
from models import AttentionClassifier
from utils import train
from data_trf import load_imdb

# Q5: simple self-attention on IMDb with the Q3 baseline settings (no tuning needed).
LR = 1e-3
BATCH = 64
EPOCHS = 5
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)

(x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)

os.makedirs("results", exist_ok=True)
with open("results/q5_imdb.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["dataset", "pool", "lr", "batch", "epochs", "final_val_acc", "best_val_acc"])

    for pool in ["select", "max"]:
        print(f"imdb / {pool}")
        torch.manual_seed(0)
        random.seed(0)
        model = AttentionClassifier(vocab_size=len(i2w), numcls=numcls, pool=pool, attention="simple")
        accs = train(model, x_train, y_train, x_val, y_val, w2i[".pad"],
                     lr=LR, batch_size=BATCH, epochs=EPOCHS, device=device)
        writer.writerow(["imdb", pool, LR, BATCH, EPOCHS, round(accs[-1], 3), round(max(accs), 3)])