import sys; sys.path.append(".")
import torch
from utils import pad_batch, batches
from data_trf import load_imdb

# small example
out = pad_batch([[12, 5, 87], [4, 9, 31, 2, 66], [7, 1]], pad_idx=0)
print(out)
assert out.shape == (3, 5) and out.dtype == torch.long

# long sequences get cut to 256
assert pad_batch([[1] * 300, [2] * 10], pad_idx=0).shape == (2, 256)

# real data
(x_train, y_train), _, (i2w, w2i), _ = load_imdb(final=False)
inputs, labels = next(batches(x_train, y_train, 32, w2i[".pad"]))
print("batch shape:", inputs.shape, "labels shape:", labels.shape)
print([i2w[w] for w in inputs[0].tolist()][:30])
print("All tests passed")