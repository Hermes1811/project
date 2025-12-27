import os, json, argparse, torch, torch.nn as nn
from tokenizers import SimpleBPE, SentencePieceTok
from transformer_model import TransformerSeq2Seq, PosMode
from mamba_model import SimpleMamba
from quantization_utils import export_onnx, ort_infer

def load_jsonl(p): 
    import json
    with open(p,"r",encoding="utf-8") as f:
        for line in f: o=json.loads(line); yield o["en"],o["de"]

def build_tokenizers(kind="bpe", sp_vocab=300):
    ens=[en for en,_ in load_jsonl("data/train.jsonl")]
    des=[de for _,de in load_jsonl("data/train.jsonl")]
    if kind=="sp":
        en=SentencePieceTok("spm/en", sp_vocab); de=SentencePieceTok("spm/de", sp_vocab)
        en.train(ens); de.train(des); return en,de
    else:
        en=SimpleBPE(2000); de=SimpleBPE(2000); en.fit(ens); de.fit(des); return en,de

def collate(batch, tok_en, tok_de, max_len=40):
    srcs, tins, touts = [], [], []
    for en,de in batch:
        s=tok_en.encode(en)[:max_len]; t=tok_de.encode(de)[:max_len]
        ti=t[:-1] if len(t)>1 else t; to=t[1:] if len(t)>1 else t
        srcs.append(s); tins.append(ti); touts.append(to)
    pe = tok_en.pad_id if hasattr(tok_en,"pad_id") else 0
    pd = tok_de.pad_id if hasattr(tok_de,"pad_id") else 0
    def pad(seq,p):
        m=max(len(x) for x in seq)
        import torch
        return torch.tensor([x+[p]*(m-len(x)) for x in seq],dtype=torch.long)
    return pad(srcs,pe), pad(tins,pd), pad(touts,pd), pe, pd

def batches(path, bs=8):
    data=list(load_jsonl(path))
    for i in range(0,len(data),bs): yield data[i:i+bs]

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--device",type=str,default="cpu")
    ap.add_argument("--model",type=str,default="transformer",
                    choices=["transformer","transformer_rope","transformer_sp","mamba"])
    ap.add_argument("--epochs",type=int,default=5)
    ap.add_argument("--batch_size",type=int,default=8)
    ap.add_argument("--lr",type=float,default=1e-4)
    ap.add_argument("--sp_vocab",type=int,default=300)         # 修复小语料
    ap.add_argument("--ptq_int8",action="store_true")          # 导出 ONNX 并用 ORT 测速
    args=ap.parse_args()

    assert os.path.exists("data/train.jsonl"), "请先运行: python download_dataset.py"
    device=torch.device(args.device if torch.cuda.is_available() or args.device=="cpu" else "cpu")

    # tokenizer
    if args.model=="transformer_sp": tok_en,tok_de=build_tokenizers("sp", args.sp_vocab)
    else: tok_en,tok_de=build_tokenizers("bpe")
    src_vocab = args.sp_vocab if args.model=="transformer_sp" else len(tok_en.id2word)
    tgt_vocab = args.sp_vocab if args.model=="transformer_sp" else len(tok_de.id2word)
    pad_id = 0 if args.model=="transformer_sp" else tok_de.pad_id

    # model
    if args.model=="mamba":
        model=SimpleMamba(src_vocab,tgt_vocab, d_model=256, pad_id=pad_id)
    else:
        pos = PosMode.SIN if args.model=="transformer" else (PosMode.ROPE if args.model=="transformer_rope" else PosMode.SIN)
        model=TransformerSeq2Seq(src_vocab,tgt_vocab, d_model=256, nhead=8, num_layers=3, ff=512, dropout=0.1, pos=pos, pad_id=pad_id)
    model.to(device)
    opt=torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn=nn.CrossEntropyLoss(ignore_index=pad_id)

    # train
    model.train()
    for ep in range(1, args.epochs+1):
        los=[]
        for batch in batches("data/train.jsonl", bs=args.batch_size):
            src,tin,tout,_,_=collate(batch,tok_en,tok_de)
            src,tin,tout=src.to(device),tin.to(device),tout.to(device)
            logit=model(src,tin)
            B,L,V=logit.size()
            loss=loss_fn(logit.reshape(B*L,V), tout.reshape(B*L))
            opt.zero_grad(); loss.backward(); opt.step()
            los.append(loss.item())
        print(f"[{args.model}] epoch {ep}/{args.epochs} train_loss={sum(los)/len(los):.4f}")

    # test
    model.eval(); tests=[]
    with torch.no_grad():
        for batch in batches("data/test.jsonl", bs=args.batch_size):
            src,tin,tout,_,_=collate(batch,tok_en,tok_de)
            src,tin,tout=src.to(device),tin.to(device),tout.to(device)
            logit=model(src,tin)
            B,L,V=logit.size()
            tests.append(loss_fn(logit.reshape(B*L,V), tout.reshape(B*L)).item())
    print(f"[{args.model}] test_loss={sum(tests)/len(tests):.4f}")

    # optional PTQ (ONNX + ORT)
    if args.ptq_int8:
        print("Exporting ONNX & benchmarking ORT (CPU)...")
        # 取一批数据导出
        import itertools
        a_batch=next(itertools.islice(batches("data/test.jsonl", bs=args.batch_size),0,1))
        src,tin,_,_,_=collate(a_batch,tok_en,tok_de)
        src,tin=src.to("cpu"), tin.to("cpu")
        onnx_path=export_onnx(model.to("cpu"), src, tin, path=f"{args.model}.onnx")
        latency=ort_infer(onnx_path, src, tin, repeat=20)
        print(f"[ORT-CPU] avg latency per run: {latency*1000:.2f} ms")
