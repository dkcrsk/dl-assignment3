"""shared data handling and training loop (Q1–3).

Everyone imports from this file, so push working versions early.
"""
import torch
import random
import torch.nn.functional as F

MAX_LEN = 256

#q1
def pad_batch(seqs, pad_idx, max_len=MAX_LEN):

    seqs = [seq[:max_len] for seq in seqs]
    longest = max(len(seq) for seq in seqs)
    padded = [seq + [pad_idx] * (longest - len(seq)) for seq in seqs]

    return torch.tensor(padded, dtype=torch.long)



def batches(x, y, batch_size, pad_idx, shuffle=True):
    
    starts = list(range(0, len(x), batch_size))
    if shuffle:
        random.shuffle(starts)

    for i in starts:
        inputs = pad_batch(x[i:i + batch_size], pad_idx)
        labels = torch.tensor(y[i:i + batch_size], dtype=torch.long)
        yield inputs, labels


def train(model, x_train, y_train, x_val, y_val, pad_idx,
          lr=1e-3, batch_size=64, epochs=1, device="cpu"):
    
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    accs = []

    for epoch in range(epochs):
        model.train()
        for inputs, labels in batches(x_train, y_train, batch_size, pad_idx):
            inputs, labels = inputs.to(device), labels.to(device)

            out = model(inputs)                    
            loss = F.cross_entropy(out, labels)    

            opt.zero_grad()                        
            loss.backward()                        
            opt.step()                             

        acc = evaluate(model, x_val, y_val, pad_idx, device=device)
        accs.append(acc)
        print(f"  epoch {epoch + 1}: loss {loss.item():.3f}, val acc {acc:.3f}")

    return accs


@torch.no_grad()
def evaluate(model, x_val, y_val, pad_idx, batch_size=256, device="cpu"):
    
    model.eval()
    correct = 0
    for inputs, labels in batches(x_val, y_val, batch_size, pad_idx, shuffle=False):
        out = model(inputs.to(device))
        predictions = out.argmax(dim=1)            
        correct += (predictions == labels.to(device)).sum().item()
    return correct / len(y_val)

def warmup_scheduler(opt, warmup_steps):
    # linear learning-rate warmup from 0 to the full rate over warmup_steps, then constant.
    # call scheduler.step() after every opt.step()
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / warmup_steps))
