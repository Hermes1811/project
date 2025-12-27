import os, sentencepiece as spm

class SimpleBPE:
    def __init__(self, vocab_size=8000, lower=True):
        self.vocab_size=vocab_size; self.lower=lower; self.word2id={}; self.id2word=[]
    def fit(self, texts):
        from collections import Counter
        if self.lower: texts=[t.lower() for t in texts]
        cnt=Counter(); [cnt.update(t.strip().split()) for t in texts]
        specials=["<pad>","<unk>","<bos>","<eos>"]
        most=[w for w,_ in cnt.most_common(self.vocab_size-len(specials))]
        self.id2word=specials+most; self.word2id={w:i for i,w in enumerate(self.id2word)}
    def encode(self, text):
        if self.lower: text=text.lower()
        ids=[self.word2id.get(w,self.word2id["<unk>"]) for w in text.strip().split()]
        return [self.word2id["<bos>"]]+ids+[self.word2id["<eos>"]]
    def decode(self, ids): 
        toks=[self.id2word[i] for i in ids if i<len(self.id2word)]
        return " ".join([x for x in toks if x not in {"<bos>","<eos>","<pad>"}])
    @property
    def pad_id(self): return self.word2id["<pad>"]

class SentencePieceTok:
    def __init__(self, model_prefix="spm/en", vocab_size=300):  # 默认更小词表，避免小语料报错
        self.prefix=model_prefix; self.vocab_size=vocab_size; self.sp=spm.SentencePieceProcessor()
    def train(self, texts):
        os.makedirs(os.path.dirname(self.prefix), exist_ok=True)
        txt=f"{self.prefix}.train.txt"
        with open(txt,"w",encoding="utf-8") as f:
            for t in texts: f.write(t+"\n")
        spm.SentencePieceTrainer.Train(
            f"--input={txt} --model_prefix={self.prefix} --vocab_size={self.vocab_size} "
            f"--bos_id=1 --eos_id=2 --pad_id=0 --unk_id=3 --model_type=bpe "
            f"--hard_vocab_limit=false --character_coverage=1.0")
        self.sp.load(f"{self.prefix}.model")
    def encode(self, text): return self.sp.encode(text,out_type=int)
    def decode(self, ids): return self.sp.decode(ids)
    @property
    def pad_id(self): return 0
