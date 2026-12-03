import sys, os, csv; sys.path.append(".")
import torch
from models import Baseline
from utils import train
from data_trf import load_imdb, load_imdb_synth, load_xor

# hyperparameters
LR = 1e-3
BATCH = 64
EPOCHS = 5
device = "mps" if torch.backends.mps.is_available() else "cpu"  
print("device:", device)

datasets = {
    "imdb": lambda: load_imdb(final=False),
    "synth": load_imdb_synth,
    "xor": load_xor,
}

os.makedirs("results", exist_ok=True)
with open("results/q3.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["dataset", "pool", "lr", "batch", "epochs", "final_val_acc", "best_val_acc"])

    for name, loader in datasets.items():
        (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = loader()
        for pool in ["mean", "max", "select"]:
            print(f"{name} / {pool}")
            torch.manual_seed(0)
            model = Baseline(vocab_size=len(i2w), numcls=numcls, pool=pool)
            accs = train(model, x_train, y_train, x_val, y_val, w2i[".pad"],
                         lr=LR, batch_size=BATCH, epochs=EPOCHS, device=device)
            writer.writerow([name, pool, LR, BATCH, EPOCHS, round(accs[-1], 3), round(max(accs), 3)])