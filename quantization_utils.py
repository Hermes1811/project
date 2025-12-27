import time, torch, onnx, onnxruntime as ort
def export_onnx(model, src, tgt_in, path="model.onnx"):
    model.eval()
    torch.onnx.export(model, (src,tgt_in), path, input_names=['src','tgt_in'], output_names=['logits'],
                      opset_version=17, dynamic_axes={'src':{0:'B',1:'Ls'}, 'tgt_in':{0:'B',1:'Lt'}, 'logits':{0:'B',1:'Lt'}})
    onnx.load(path)  # sanity
    return path

def ort_infer(onnx_path, src, tgt_in, repeat=20):
    sess=ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    src_np=src.cpu().numpy(); tgt_np=tgt_in.cpu().numpy()
    # warmup
    for _ in range(3): sess.run(None, {"src":src_np,"tgt_in":tgt_np})
    t0=time.time()
    for _ in range(repeat): sess.run(None, {"src":src_np,"tgt_in":tgt_np})
    t1=time.time()
    return (t1-t0)/repeat
