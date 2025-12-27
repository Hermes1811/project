import torch, torch.nn as nn

class SimpleMamba(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=256, state=128, dropout=0.1, pad_id=0):
        super().__init__()
        self.src=nn.Embedding(src_vocab,d_model,padding_idx=pad_id)
        self.tgt=nn.Embedding(tgt_vocab,d_model,padding_idx=pad_id)
        self.A=nn.Parameter(torch.full((state,), -0.5))
        self.B=nn.Linear(d_model,state,bias=False)
        self.C=nn.Linear(state,d_model,bias=False)
        self.D=nn.Linear(d_model,d_model,bias=False)
        self.act=nn.SiLU(); self.drop=nn.Dropout(dropout)
        self.out=nn.Linear(d_model,tgt_vocab); self.pad_id=pad_id

    def ssm(self,x):  # x:[B,L,D] -> [B,L,D]
        B,L,D=x.size(); s=x.new_zeros(B,self.B.out_features); ys=[]
        for t in range(L):
            g=self.act(x[:,t,:]); s=s*torch.exp(self.A)+self.B(g); y=g*(self.C(s)+self.D(x[:,t,:])); ys.append(y)
        return torch.stack(ys,1)

    def forward(self, src, tgt_in):
        ctx=self.ssm(self.drop(self.src(src)))[:,-1,:]
        h=self.ssm(self.drop(self.tgt(tgt_in))+ctx.unsqueeze(1))
        return self.out(h)
