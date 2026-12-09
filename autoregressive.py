"""GPT-style character model (Q10–14).

Reuses Embeddings (Q8) and TransformerBlock(causal=True) (Q9/Q11) from models.py.
"""
import csv, math, os, re, time
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributions as dist

from models import Embeddings, TransformerBlock
from utils import warmup_scheduler


# ----------------------------------------------------------------------------------------------
# Q10: batches of random slices
# ----------------------------------------------------------------------------------------------
@torch.no_grad()                                  # batches are data, never nodes in the graph
def sample_batch(data, batch_size, length):
    """Q10. data: 1D long tensor. Returns (batch_size, length) long tensor of random slices.
    Call with length L+1, then input = b[:, :-1], target = b[:, 1:]."""
    starts = torch.randint(0, data.size(0) - length + 1, (batch_size,))   # starts in [0, N-length]
    idx = starts[:, None] + torch.arange(length)[None, :]                 # (batch_size, length)
    return data[idx].long()                                               # one indexing op, no loop


def input_target(data, batch_size, context, device="cpu"):
    """Sample slices of length context+1 and split them into input and target (shifted left)."""
    b = sample_batch(data, batch_size, context + 1).to(device)
    return b[:, :-1], b[:, 1:]


# ----------------------------------------------------------------------------------------------
# Q11: the model
# ----------------------------------------------------------------------------------------------
class GPT(nn.Module):
    """Q11: token emb + position emb -> causal transformer blocks -> linear to vocab.
    No global pool: returns logits of size (batch, time, vocab)."""

    def __init__(self, vocab_size, emb=300, heads=6, depth=6, context=256, dropout=0.1):
        super().__init__()
        self.context = context
        self.embedding = Embeddings(vocab_size, emb, max_len=context, pos_emb=True)
        self.blocks = nn.Sequential(
            *[TransformerBlock(emb, heads=heads, dropout=dropout, causal=True) for _ in range(depth)])
        self.toprobs = nn.Linear(emb, vocab_size)

    def forward(self, x):          # (batch, time) -> (batch, time, vocab)
        x = self.embedding(x)      # (batch, time, emb): tokens + positions
        x = self.blocks(x)         # (batch, time, emb): causal self-attention, no pooling
        return self.toprobs(x)     # (batch, time, vocab) logits; softmax happens in the loss


def lm_loss(logits, target):
    """Cross entropy at every position, per token. cross_entropy wants the class dim second,
    so (batch, time, vocab) -> (batch, vocab, time) against a (batch, time) target."""
    return F.cross_entropy(logits.transpose(1, 2), target, reduction="sum") / target.numel()


# ----------------------------------------------------------------------------------------------
# Q12: validation loss in bits, last position only
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def validation_bits(model, data, context=256, batch_size=32, num_batches=1000, device="cpu"):
    """Q12: average -log2 p(target) of the LAST token only, over num_batches random slices."""
    was_training = model.training
    model.eval()
    total, n = 0.0, 0
    for _ in range(num_batches):
        x, y = input_target(data, batch_size, context, device)
        logits = model(x)[:, -1, :]                                       # full-context prediction
        total += F.cross_entropy(logits, y[:, -1], reduction="sum").item()   # nats
        n += y.size(0)
    model.train(was_training)
    return total / n / math.log(2)                                        # nats -> bits


# ----------------------------------------------------------------------------------------------
# Q13: sampling
# ----------------------------------------------------------------------------------------------
def sample(lnprobs, temperature=1.0):
    """Given in the assignment: sample an index from logits."""
    if temperature == 0.0:
        return lnprobs.argmax()
    p = F.softmax(lnprobs / temperature, dim=0)
    return dist.Categorical(p).sample()


@torch.no_grad()
def generate(model, seed, length=200, temperature=1.0, context=256):
    """Q13: seed is a 1D long tensor of S=16 chars. Repeatedly predict the next char
    from the last position and append it. Returns the full 1D sequence."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    seq = seed.long().to(device)
    for _ in range(length):
        logits = model(seq[-context:][None, :])                           # (1, time, vocab)
        nxt = sample(logits[0, -1, :], temperature)
        seq = torch.cat([seq, nxt.view(1)])
    model.train(was_training)
    return seq


def random_seed(data, length=16):
    """A random seed of S characters from (validation) data."""
    return sample_batch(data, 1, length)[0]


def decode(seq, i2c):
    return "".join(i2c[c] for c in seq.tolist())


# ----------------------------------------------------------------------------------------------
# Training loop for Q12–14: per-token loss, gradient clipping, warmup (+ optional cosine decay)
# ----------------------------------------------------------------------------------------------
def train_lm(model, train_data, val_data, i2c, num_batches, batch_size=32, lr=3e-4, warmup=2000,
             clip=1.0, cosine=False, eval_every=10_000, val_batches=1000, val_batch_size=32,
             log_every=100, device="cpu", csv_path=None, tb_dir=None, tag="", log=print):
    """Returns a history dict. Every eval_every batches (and at batch 0) it computes the
    validation loss in bits and prints a sample from a random 16-character validation seed."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    if cosine:
        def factor(step):
            if step < warmup:
                return (step + 1) / warmup
            done = min(1.0, (step - warmup) / max(1, num_batches - warmup))
            return 0.5 * (1 + math.cos(math.pi * done))
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    else:
        scheduler = warmup_scheduler(opt, warmup)                         # linear warmup, then constant

    writer = None
    if tb_dir is not None:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(tb_dir)
        except ImportError:
            log("tensorboard not installed, skipping")

    hist = {"step": [], "loss": [], "gnorm": [], "val_step": [], "val_bits": [], "samples": []}
    csv_file = None
    if csv_path is not None:
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        new_file = not os.path.exists(csv_path)
        csv_file = open(csv_path, "a", newline="")
        csv_writer = csv.writer(csv_file)
        if new_file:
            csv_writer.writerow(["tag", "step", "kind", "value", "lr", "batch", "seconds"])

    def evaluate(step, seconds):
        vb = validation_bits(model, val_data, model.context, val_batch_size, val_batches, device)
        seed = random_seed(val_data)
        text = decode(generate(model, seed, 200, 1.0, model.context), i2c)
        hist["val_step"].append(step); hist["val_bits"].append(vb); hist["samples"].append((text[:16], text[16:]))
        log(f"--- batch {step}: validation {vb:.4f} bits/char\n  seed:   {text[:16]!r}\n  sample: {text[16:]!r}")
        if writer is not None:
            writer.add_scalar("val/bits", vb, step); writer.add_text("sample", text, step)
        if csv_file is not None:
            csv_writer.writerow([tag, step, "val_bits", round(vb, 5), lr, batch_size, round(seconds)])
            csv_writer.writerow([tag, step, "sample", text, lr, batch_size, round(seconds)])
            csv_file.flush()

    start = time.time()
    evaluate(0, 0)
    model.train()
    acc_loss = acc_g = 0.0
    for step in range(1, num_batches + 1):
        x, y = input_target(train_data, batch_size, model.context, device)
        loss = lm_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        gnorm = nn.utils.clip_grad_norm_(model.parameters(), clip)       # norm before clipping
        opt.step()
        scheduler.step()

        bits = loss.item() / math.log(2)
        acc_loss += bits; acc_g += gnorm.item()
        if writer is not None:
            writer.add_scalar("train/bits", bits, step)
            writer.add_scalar("train/grad_norm", gnorm.item(), step)
            writer.add_scalar("train/lr", scheduler.get_last_lr()[0], step)
        if step % log_every == 0:
            hist["step"].append(step); hist["loss"].append(acc_loss / log_every); hist["gnorm"].append(acc_g / log_every)
            if csv_file is not None:
                csv_writer.writerow([tag, step, "train_bits", round(acc_loss / log_every, 5), lr, batch_size, round(time.time() - start)])
                csv_writer.writerow([tag, step, "grad_norm", round(acc_g / log_every, 5), lr, batch_size, round(time.time() - start)])
            acc_loss = acc_g = 0.0
        if step % eval_every == 0:
            evaluate(step, time.time() - start)

    if csv_file is not None:
        csv_file.close()
    if writer is not None:
        writer.close()
    return hist


# ----------------------------------------------------------------------------------------------
# Optional for Q14: fraction of generated sentences that the toy grammar can produce
# ----------------------------------------------------------------------------------------------
_NP = (r"(a|the)( (short|quick|busy|nice|gorgeous|spectacular|reluctant|systematic|willowy|engaged|synthetic))? "
       r"(mouse|bunny|cat|dog|man|woman|person|bear|koala|judge|businessman|businesswoman|lawyer|teacher|engineer)")
_VP = r"(walked|walks|ran|runs|goes|went|hiked)"
_PREP = r"(on|with|to|for|at)"


def is_grammatical(s, depth=0):
    """True if s can be derived from '_s' in data_trf.TOY."""
    if depth > 20:
        return False
    for adv in ("briefly", "quickly", "impatiently"):                    # _s -> _s _adv
        if s.endswith(" " + adv) and is_grammatical(s[:-len(adv) - 1], depth + 1):
            return True
    m = re.match(f"{_NP} {_VP}", s)
    if not m:
        return False
    rest = s[m.end():]
    if rest == "" or re.fullmatch(f" {_PREP} {_NP}", rest) or re.fullmatch(rf" \( {_PREP} {_NP} \)", rest):
        return True
    c = re.match(r" (while|but) (.*)$", rest)
    if c and is_grammatical(c.group(2), depth + 1):
        return True
    c = re.match(r" \( (while|but) (.*) \)$", rest)
    return bool(c and is_grammatical(c.group(2), depth + 1))


def grammatical_fraction(model, val_data, i2c, n_samples=20, temperature=1.0):
    """Generate n_samples sequences of 400 chars and check the complete sentences in them."""
    ok = total = 0
    for _ in range(n_samples):
        text = decode(generate(model, random_seed(val_data), 400, temperature, model.context), i2c)[16:]
        for sent in text.split(" . ")[1:-1]:                              # drop partial first/last
            total += 1
            ok += is_grammatical(sent.strip())
    return ok / max(total, 1), total
