import time, json, subprocess, sys, pathlib

MODELS=[("transformer","cpu"),("transformer_rope","cpu"),("transformer_sp","cpu"),("mamba","cpu")]

def run_model(name, device):
    cmd=[sys.executable,"training_and_testing.py","--model",name,"--device",device]
    t0=time.time()
    out=subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    t1=time.time()
    stdout=out.stdout if out.stdout else out.stderr
    test_loss=None
    for line in (stdout or "").strip().splitlines()[::-1]:
        if "test_loss=" in line:
            try:
                test_loss=float(line.split("test_loss=")[-1]); break
            except: pass
    return {"name":name,"device":device,"elapsed_sec":round(t1-t0,2),"test_loss":test_loss,
            "stdout_tail":"\n".join((stdout or "").strip().splitlines()[-6:])}

if __name__=="__main__":
    results=[]
    for n,d in MODELS:
        print(f"\n=== Running {n} on {d} ===")
        r=run_model(n,d); results.append(r); print(r)
        pathlib.Path("experiment_results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    print("\nSaved to experiment_results.json")
