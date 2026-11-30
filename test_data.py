"""Run once after setup: checks that every dataset loader works."""
from data_trf import load_imdb, load_imdb_synth, load_xor, load_toy

# Classification datasets: lists of lists of word indices
for name, loader in [("imdb", lambda: load_imdb(final=False)),
                     ("synth", load_imdb_synth),
                     ("xor", load_xor)]:
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = loader()
    print(f"{name}: {len(x_train)} train, {len(x_val)} val, "
          f"vocab {len(i2w)}, classes {numcls}, pad index {w2i['.pad']}")
    print("  example:", [i2w[w] for w in x_train[0]][:20], "label:", y_train[0])

# Autoregressive dataset: character tensors
(train, test), (i2c, c2i) = load_toy(final=False)
print(f"toy: train {train.shape}, test {test.shape}, vocab {len(i2c)}")
print("  sample:", "".join(i2c[c] for c in train[:200].tolist()))
