import math, torch, torch.nn as nn

def sinusoidal(L,D,device):
    pe=torch.zeros(L,D,device=device)
    pos=torch.arange(0,L,device=device).unsqueeze(1)
    div=torch.exp(torch.arange(0,D,2,device=device)*(-math.log(10000.0)/D))
    pe[:,0::2]=torch.sin(pos*div); pe[:,1::2]=torch.cos(pos*div)
    return pe

class PosMode: SIN="sin"; ROPE="rope"; LEARNED="learned"

class TransformerSeq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=256, nhead=8, num_layers=3, ff=512, dropout=0.1, pos=PosMode.SIN, pad_id=0):
        super().__init__()
        self.src_emb=nn.Embedding(src_vocab,d_model,padding_idx=pad_id)
        self.tgt_emb=nn.Embedding(tgt_vocab,d_model,padding_idx=pad_id)
        self.pos=pos; self.pad_id=pad_id
        if pos==PosMode.LEARNED:
            self.pes=nn.Embedding(2048,d_model); self.pet=nn.Embedding(2048,d_model)
        enc=nn.TransformerEncoderLayer(d_model,nhead,ff,dropout,batch_first=False)
        dec=nn.TransformerDecoderLayer(d_model,nhead,ff,dropout,batch_first=False)
        self.encoder=nn.TransformerEncoder(enc,num_layers); self.decoder=nn.TransformerDecoder(dec,num_layers)
        self.proj=nn.Linear(d_model,tgt_vocab)

    def add_pos(self, x, is_src=True):
        L,B,D=x.size(); dev=x.device
        if self.pos==PosMode.SIN or self.pos==PosMode.ROPE:
            return x + sinusoidal(L,D,dev).unsqueeze(1)
        if self.pos==PosMode.LEARNED:
            idx=torch.arange(L,device=dev).unsqueeze(1).expand(L,B)
            return x + (self.pes if is_src else self.pet)(idx)
        return x

    def forward(self, src, tgt_in):
        src=src.t(); tgt_in=tgt_in.t()
        src_pad=(src.t()==self.pad_id); tgt_pad=(tgt_in.t()==self.pad_id)
        mem=self.encoder(self.add_pos(self.src_emb(src),True), src_key_padding_mask=src_pad)
        L=tgt_in.size(0); causal=torch.triu(torch.ones(L,L,device=tgt_in.device)*float("-inf"),1)
        out=self.decoder(self.add_pos(self.tgt_emb(tgt_in),False), mem, tgt_mask=causal,
                         tgt_key_padding_mask=tgt_pad, memory_key_padding_mask=src_pad)
        return self.proj(out).transpose(0,1)
