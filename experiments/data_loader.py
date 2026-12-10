from pathlib import Path

import numpy as np

from tokenizers import Tokenizer
from tokenizers.trainers import BpeTrainer
from tokenizers.models import BPE

from minigrad import Tensor

# VOCAB_SIZE = 40256
# tokenizer = Tokenizer(BPE())
# trainer = BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=["<pad>", "<eos>", "<bos>"])

# # training
# tokenizer.train(files=["./data/wikitext2_raw_train.txt"], trainer=trainer)

# # # saving
# tokenizer.save("experiments/tokenizer.json")

# loading
texts = Path("./data/wikitext2_raw_train.txt").read_text(encoding="utf-8")
texts = "the cat sat on mat"

tokenizer = Tokenizer.from_file("experiments/tokenizer.json")
ids = tokenizer.encode(texts).ids

VOCAB_SIZE = 40256
CONTEXT_WIN = 512
BATCH_SIZE = 8
PAD = tokenizer.encode("<pad>").ids[0]


TOTAL_TOKENS = len(ids)
ids.append(PAD)


def get_batch():
    ix = np.random.randint(0, TOTAL_TOKENS - CONTEXT_WIN, size=BATCH_SIZE)

    x = [ids[i : i + CONTEXT_WIN] for i in ix]
    y = [ids[i + 1 : i + CONTEXT_WIN + 1] for i in ix]

    return Tensor(x, dtype=np.int32), Tensor(y, dtype=np.int32)
