import sys; sys.path.append(".")
from models import Baseline
from utils import batches
from data_trf import load_imdb

(x_train, y_train), _, (i2w, w2i), numcls = load_imdb(final=False)
inputs, labels = next(batches(x_train, y_train, 32, w2i[".pad"]))

for pool in ["mean", "max", "select"]:
    model = Baseline(vocab_size=len(i2w), numcls=numcls, pool=pool)
    out = model(inputs)
    print(pool, "->", out.shape)
    assert out.shape == (32, numcls)
print("All tests passed")