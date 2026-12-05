import sys, os, csv, time, random; sys.path.append(".")
import torch
import torch.nn.functional as F
from models import AttentionClassifier
from utils import batches, evaluate
from data_trf import load_imdb_synth, load_xor

# Q7: the grid search of Q5, repeated with full self-attention (same grid, seeds and stopping rule).
# Usage: python experiments/q7_tuning.py          (both datasets)
#        python experiments/q7_tuning.py synth    (only one dataset)

ATTENTION = "full"

LRS = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
BATCHES = [16, 32, 64]
SETTINGS = {
    # max_epochs: upper limit; patience: stop after this many epochs without improvement
    "synth": dict(loader=load_imdb_synth, max_epochs=100, patience=20, seeds=[0]),
    "xor":   dict(loader=load_xor,        max_epochs=50,  patience=10, seeds=[0, 1, 2]),
}
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)


def run(data, lr, batch_size, seed, max_epochs, patience):
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = data
    pad = w2i[".pad"]
    torch.manual_seed(seed)
    random.seed(seed)                                  # batch order
    model = AttentionClassifier(len(i2w), numcls, pool="select", attention=ATTENTION).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    accs, best, since_best = [], 0.0, 0
    for epoch in range(max_epochs):
        model.train()
        for inputs, labels in batches(x_train, y_train, batch_size, pad):
            loss = F.cross_entropy(model(inputs.to(device)), labels.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()

        acc = evaluate(model, x_val, y_val, pad, device=device)
        accs.append(acc)
        if acc > best + 0.005:                         # count only real improvements
            best, since_best = acc, 0
        else:
            since_best += 1
        if acc >= 0.999 or since_best >= patience:     # solved, or stuck
            break
    return accs


names = sys.argv[1:] or list(SETTINGS)
os.makedirs("results", exist_ok=True)

for name in names:
    s = SETTINGS[name]
    data = s["loader"]()
    summary_path, curves_path = f"results/q7_{name}.csv", f"results/q7_{name}_curves.csv"

    with open(summary_path, "w", newline="") as fs, open(curves_path, "w", newline="") as fc:
        summary, curves = csv.writer(fs), csv.writer(fc)
        summary.writerow(["dataset", "attention", "pool", "lr", "batch", "seed", "epochs_run",
                          "best_val_acc", "best_epoch", "final_val_acc"])
        curves.writerow(["dataset", "attention", "lr", "batch", "seed", "epoch", "val_acc"])

        for lr in LRS:
            for batch_size in BATCHES:
                for seed in s["seeds"]:
                    start = time.time()
                    accs = run(data, lr, batch_size, seed, s["max_epochs"], s["patience"])
                    best = max(accs)
                    summary.writerow([name, ATTENTION, "select", lr, batch_size, seed, len(accs),
                                      round(best, 3), accs.index(best) + 1, round(accs[-1], 3)])
                    for epoch, acc in enumerate(accs, start=1):
                        curves.writerow([name, ATTENTION, lr, batch_size, seed, epoch, round(acc, 4)])
                    fs.flush(); fc.flush()                 # keep results if interrupted
                    print(f"{name} lr={lr} batch={batch_size} seed={seed}: "
                          f"best {best:.3f} at epoch {accs.index(best) + 1}/{len(accs)} "
                          f"({time.time() - start:.0f}s)")

    with open(summary_path) as f:
        rows = list(csv.DictReader(f))
    top = max(rows, key=lambda r: (float(r["best_val_acc"]), -int(r["best_epoch"])))
    print(f"\nbest for {name}: lr={top['lr']} batch={top['batch']} seed={top['seed']} "
          f"-> {top['best_val_acc']} at epoch {top['best_epoch']}\n")