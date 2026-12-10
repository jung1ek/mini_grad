import os
from minigrad import Tensor
from minigrad import nn
# from utils.bpe_trainer import BPETokenizer
import numpy as np

np.random.seed(101)

batch_size = 32
block_size = 8 # context len for prediction
max_iters = 100
eval_interval = 300
learning_rate = 1e-2
eval_iters = 200
n_embed = 32

with open('data/shakespear.txt','r') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

ctoi = {ch:i for i,ch in enumerate(chars)}
itoc = {i:ch for i,ch in enumerate(chars)}

encode = lambda s: [ctoi[c] for c in s]
decode = lambda l: ''.join([itoc[i] for i in l])

data = encode(text)
n = int(len(data)*0.9)
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    if split == "train":
        data  = train_data
    else:
        data = val_data
    ix = np.random.randint(0,len(data)-block_size,(batch_size,))
    x = [data[i:i+block_size] for i in ix]
    y = [data[i+1:i+block_size+1] for i in ix]
    return Tensor(x,dtype=np.int8), Tensor(y,dtype=np.int8)

class BigramLanguageModel(nn.Module):
    
    def __init__(self):
        super().__init__()
        # lookup table
        self.token_embedding = nn.Embedding(vocab_size,n_embed)
        self.pos_embedding = nn.Embedding(block_size,n_embed)
    
        self.lm_head = nn.Linear(n_embed,vocab_size)
        self.criterion = nn.CrossEntropyLoss()
    
    def forward(self,idx,targets=None):
        B, T = idx.shape

        tok_embed = self.token_embedding(idx)
        pos_embed = self.pos_embedding(Tensor.arange(T,dtype=np.int8).reshape(1,T).expand(B,T))
        x = tok_embed + pos_embed
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B,T,C = logits.shape
            logits = logits.view(B*T,vocab_size)
            targets = targets.view(B*T,vocab_size)
            loss = self.criterion.forward(logits,targets)
        return logits,loss

    def generate(self,idx,max_new_token):
        for _ in range(max_new_token):
            logits,_ = self.forward(idx)
            last_idx = logits[-1,-1,:] # others are teacher forcing; last idx to gen new token.
            probs = last_idx.softmax(-1)
            next_idx = np.random.choice(len(probs.data),p=probs.data)
            idx = idx.cat(Tensor([[next_idx]]),dim=-1)
        return idx

bgm = BigramLanguageModel()

def train():
    Tensor.training = True
    # for _ in range(max_iters):
    for _ in range(10):
        x,y = get_batch("train")
        y_hot = np.eye(vocab_size)[y.data.astype(np.int8)]
        y = Tensor(y_hot)
        _,loss = bgm(x,y)
        loss.backward()
        for param in bgm.parameters():
            new_param = Tensor(param.value.data - learning_rate * param.value.grad.data)
            param.update(new_param)
            del new_param
        print(loss.data)

def eval():
    Tensor.training = False

if __name__=="__main__":
    train()
    # print(bgm.parameters())
    # cont = Tensor([encode("Hello, ")])
    # gen_idx = bgm.generate(cont,10)
    # print(decode(gen_idx[0].data))
