# DLVU Assignment 3B — Transformers in PyTorch

Group: Daria, [name B], [name C]

## Who does what

| Person | Role | Questions | Main file |
|---|---|---|---|
| A — [name] | Data, baseline, shared training loop, experiments on synth/XOR | Q1–3, runs for Q5, Q7, Q8 | `utils.py` |
| B — [name] | Attention and transformer block | Q4, Q6, Q8 (code), Q9 | `models.py` |
| C — [name] | Autoregressive (GPT-style) model | Q10–14 | `autoregressive.py` |

## Deadlines

- [date] — `utils.py` `pad_batch`, `train`, `evaluate` pushed (A). Others depend on this.
- [date] — all code works, untuned
- [date] — experiments done, results in `results/`
- [date] — report written, everyone has proofread someone else's sections
- [date] — official deadline

## Setup (once per person)

```bash
git clone https://github.com/<owner>/dlvu-assignment3b.git
cd dlvu-assignment3b
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python test_data.py                # should print sizes for imdb, synth, xor, toy
```

`data_trf.py` comes from https://gist.github.com/pbloem/1e7750850d3e1095e3ccfb3e98e3db77 — do not edit it.

## Conventions (follow these so our code fits together)

- Tensor layout is always `(batch, time, emb)`. Attention weights are `(batch, time, time)`, or `(batch, heads, time, time)` for multi-head.
- Models return **logits** (no softmax inside the model). Use `F.cross_entropy`, which applies the softmax itself.
- Cut classification sequences to a maximum of 256 tokens.
- Set the seed at the top of every experiment: `torch.manual_seed(0)`.
- Log every run as one line in `results/<question>.csv` (hyperparameters + final validation accuracy/loss), so the report tables are easy to make.
- Every experiment gets its own script in `experiments/`, named by question: `q3_baseline.py`, `q7_full_attention.py`, ...

## Git workflow

```bash
git pull                     # ALWAYS before you start working
# ... work, test ...
git add <your files>
git commit -m "Q4: simple self-attention"
git push
```

- Mostly edit your own file — that avoids merge conflicts.
- Need something in someone else's file? Message them instead of editing it.
- Never commit data files (`*.pkl.gz`, `enwik8.gz`) — `.gitignore` already blocks them.

## Report

Template: [link to Overleaf / Google Doc]. Each person writes their own questions; include the code snippets the questions ask for.
