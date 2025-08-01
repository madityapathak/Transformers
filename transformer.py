from collections import Counter
import json, torch, math, kagglehub, os, sys
import torch.nn as nn
from torch.utils.data import Dataset, TensorDataset, DataLoader, random_split
import torch.utils.data
import torch.nn.functional as F
device = torch.device("mps")




# first dataset wiki QnA
wiki_data_path = kagglehub.dataset_download("saurabhshahane/wikiqa-corpus")
path_cornell_corpus = kagglehub.dataset_download("rajathmc/cornell-moviedialog-corpus")
bot_tune_data_path = kagglehub.dataset_download("govindaramsriram/chatbot-dataset-for-transformers")






# os.chdir(wiki)
# os.chdir(path_cornell_corpus)
# os.chdir(tune_bot)
# !ls
wiki_qa = wiki_data_path+'/WikiQA.tsv'
corpus_movie_conv = path_cornell_corpus+'/movie_conversations.txt'
corpus_movie_lines = path_cornell_corpus+'/movie_lines.txt'
bot_dialoges = bot_tune_data_path+'/dialogs.txt'
bot_ques = bot_tune_data_path+'/input_texts.txt'
bot_ans = bot_tune_data_path+'/label_texts.txt'





def remove_punc(string):
    punctuations = '''!()-[]{};:",\\<>/@#$%^&*_~'''
    no_punct = ""
    for char in string:
        if char not in punctuations:
            no_punct += char
    return no_punct.lower().replace("\x97", " ")


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        data = train_data_loader_for_val if split == 'train' else val_data_loader
        losses = torch.zeros(eval_iters)
        i=0
        for X, Y in data:
            i+=1
            if i >= eval_iters :
                break
            logits, loss = model(X.to(device), Y.to(device))
            losses[i] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out



os.chdir(wiki_data_path)
with open(wiki_qa, 'r') as l:
    lines = l.readlines()

wiki_qna_lst = []
for line in lines:
  if line.split("\t")[-1] != '0\n':
    wiki_qna_lst.append([remove_punc(line.split("\t")[1]),remove_punc(line.split("\t")[-2])])
# print(wiki_qna_lst[1:])
    




for p in wiki_qna_lst:
  if len(p) != 2:
    print(len(p))



os.chdir(path_cornell_corpus)
with open(corpus_movie_conv, 'r') as c:
    conv = c.readlines()
with open(corpus_movie_lines, 'r', encoding='ISO-8859-1') as l:
    lines = l.readlines()

lines_dic = {}
for line in lines:
    objects = line.split(" +++$+++ ")
    line_idx = objects[0]
    lines_dic[line_idx] = objects[-1]

# lines_dic["L197"]



movie_dialog_pairs = []
for i, con in enumerate(conv):
    try:
      ids = eval(con.split(" +++$+++ ")[-1])

      for i in range(len(ids)):
          qa_pairs = []

          if i == len(ids) - 1:
              break

          first = remove_punc(lines_dic[ids[i]].strip())
          second = remove_punc(lines_dic[ids[i + 1]].strip())

          qa_pairs.append(first)
          qa_pairs.append(second)

          movie_dialog_pairs.append(qa_pairs)
    except:
      print("Error on i =", i, con)
# print(movie_dialog_pairs)



os.chdir(bot_tune_data_path)
with open(bot_dialoges, 'r') as l:
    lines = l.readlines()

# clean_text = text.replace("\n", "")
bot_dialoges_lst = []
for line in lines:
  bot_dialoges_lst.append([remove_punc(line.split("\t")[0].replace("\n", "")),remove_punc(line.split("\t")[1].replace("\n", ""))])
# print(bot_dialoges_lst)




from typing_extensions import final
# initial_training_data = movie_dialog_pairs + wiki_qna_lst + bot_dialoges_lst
initial_training_data = bot_dialoges_lst

final_training_data = []
for item in initial_training_data:
  final_training_data.append(["<SOS> USER: "+item[0]+" BOT: "+item[1]+" <EOS>"])
for p in initial_training_data:
  if len(p) != 2:
    print(len(p))











max_leng = 61
for sentence in final_training_data:
  if len(sentence[0].split())>max_leng:
    sentence[0]=sentence[0].split()[:max_leng-1]+[sentence[0].split()[-1]]
    sentence[0]=" ".join(sentence[0])
  elif len(sentence[0].split())<max_leng:
    sentence[0]=sentence[0]+" <PAD>"*(max_leng-len(sentence[0].split()))
for data in final_training_data:
  if len(data[0].split()) != max_leng:
    print("++++++++++",len(data[0].split()))






word_freq = Counter()

for item in final_training_data:
    word_freq.update(item[0].split())

# print(word_freq)
# print(len(word_freq))



# Set the minimum word frequency threshold
min_word_freq = 0

# Filter words based on their frequency to exclude those occurring less frequently than the threshold
words = [w for w in word_freq.keys() if word_freq[w] > min_word_freq]
print(len(words))









word_map = {k: v + 1 for v, k in enumerate(words)}

word_map['<UNK>'] = len(word_map) + 1
word_map['<PAD>'] = 0

token_map = dict(map(reversed, word_map.items()))
# print(word_map)
# print(token_map)
# [word_map.get(word, word_map['<UNK>'])]



encode = lambda sentence: [word_map.get(word, word_map['<UNK>']) for word in sentence]
decode = lambda seq: ' '.join([token_map.get(token, token_map[word_map['<UNK>']]) for token in seq])





batch_size = 32
tensored_data = torch.tensor([encode(item[0].split()) for item in final_training_data])

inputs = tensored_data[:,:-1]
target = tensored_data[:,1:]

dataset = TensorDataset(inputs, target)
# dataloader = DataLoader(dataset)

train_size = int(0.9 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_data_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_data_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True)
train_data_loader_for_val = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

print("train_data_loader : ",len(train_data_loader)," val_data_loader : ",len(val_data_loader),"train_data_loader_for_val : ",len(train_data_loader_for_val))

# for i, (x, y) in enumerate(train_data_loader):
#     print(x, y)
#     if i == 1:
#         break


batch_size = 16 # how many independent sequences will we process in parallel?
block_size = 60 # what is the maximum context length for predictions?
max_iters = 25
eval_interval = 1       ##  When to evaluate.Example: eval_interval = 100 → run evaluation every 100 training steps
learning_rate = 1e-3
eval_iters = 50      ##  How much data to use during evaluation.Example: eval_iters = 200 → during each evaluation, use 200 batches to compute an average loss/accuracy.
n_embd = 64
n_head = 4
n_layer = 4
dropout = 0.0
vocab_size = len(word_map)+1








class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)   # (B,T,C)
        q = self.query(x) # (B,T,C)
        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) * C**-0.5 # (B, T, C) @ (B, C, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        wei = self.dropout(wei)
        # perform the weighted aggregation of the values
        v = self.value(x) # (B,T,C)
        out = wei @ v # (B, T, T) @ (B, T, C) -> (B, T, C)
        return out

class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedFoward(nn.Module):
    """ a simple linear layer followed by a non-linearity """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self, n_embd, n_head):
        # n_embd: embedding dimension, n_head: the number of heads we'd like
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x






        # super simple bigram model
class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd) # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,C)
        x = tok_emb + pos_emb # (B,T,C)
        x = self.blocks(x) # (B,T,C)
        x = self.ln_f(x) # (B,T,C)
        logits = self.lm_head(x) # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets, ignore_index=word_map['<PAD>'])

        return logits, loss


    def generate(self, idx, max_new_tokens,is_inference=False):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)

            if is_inference and (idx == word_map["<EOS>"]).any():
                break
        return idx







model = BigramLanguageModel()
model = model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)


for iter in range(max_iters):
    i=0
    print("iter : ________________",iter)
    # if iter % eval_interval == 0 or iter == max_iters - 1:
    losses = estimate_loss()
    print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")


    context = torch.tensor(encode(["<SOS>","USER:","how","are","you","BOT:"]),dtype=torch.long, device=device).unsqueeze(0) # creates a 2-d tensor
    print(decode(model.generate(context, max_new_tokens=60)[0].tolist()))



    for inputs, targets in train_data_loader:
        print(i)
        logits, loss = model(inputs.to(device), targets.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        i += 1


try:
    main_file_path = os.path.abspath(sys.modules['__main__'].__file__)
    script_dir = os.path.dirname(main_file_path)
    os.chdir(script_dir)
    torch.save(model.state_dict(),'trained_chat_bot.pt')
    print("Saving to:", os.getcwd())
except Exception as e:
    print(e)

# try:
#     new_model = BigramLanguageModel()
#     new_model.load_state_dict(torch.load('chat_bot.pt'))
#     new_model.eval()
#     print("loaded")
# except:
#     print(failed)






# context =  torch.tensor(encode(["this","is"]),dtype=torch.long, device=device)  # creates a 1-d tensor this will not work as idx should be 2-D tensor
# context = torch.tensor(encode(["how","are","you"]),dtype=torch.long, device=device).unsqueeze(0) # creates a 2-d tensor
# context = torch.zeros((1, 1), dtype=torch.long, device=device)
# print(decode(model.generate(context, max_new_tokens=60,is_inference=True)[0].tolist()))







