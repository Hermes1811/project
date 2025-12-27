import os, random, json, pathlib, argparse
EN = ["I like machine learning .","This is a book .","He goes to school .","The weather is good today .",
      "We love natural language processing .","They play football after class .","This model learns fast .",
      "Can you help me ?","I will travel to Berlin .","She is reading a paper ."]
DE = ["Ich mag maschinelles Lernen .","Das ist ein Buch .","Er geht zur Schule .","Das Wetter ist heute gut .",
      "Wir lieben die Verarbeitung natürlicher Sprache .","Sie spielen nach dem Unterricht Fußball .",
      "Dieses Modell lernt schnell .","Kannst du mir helfen ?","Ich werde nach Berlin reisen .","Sie liest ein Paper ."]

def gen():
    i=random.randrange(len(EN)); e=EN[i]; d=DE[i]
    e=e.replace(" .", random.choice([" ."," !"])); d=d.replace(" .", random.choice([" ."," !"]))
    return e,d

def main(n_train=100, n_test=10, out_dir="data"):
    os.makedirs(out_dir, exist_ok=True)
    with open(pathlib.Path(out_dir)/"train.jsonl","w",encoding="utf-8") as f:
        for _ in range(n_train):
            en,de=gen(); f.write(json.dumps({"en":en,"de":de},ensure_ascii=False)+"\n")
    with open(pathlib.Path(out_dir)/"test.jsonl","w",encoding="utf-8") as f:
        for _ in range(n_test):
            en,de=gen(); f.write(json.dumps({"en":en,"de":de},ensure_ascii=False)+"\n")
    print("Saved to data/train.jsonl & data/test.jsonl")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--train",type=int,default=100); ap.add_argument("--test",type=int,default=10)
    ap.add_argument("--out_dir",type=str,default="data"); args=ap.parse_args()
    main(args.train,args.test,args.out_dir)
