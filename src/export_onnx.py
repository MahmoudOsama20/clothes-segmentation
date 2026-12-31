"""Export a checkpoint to ONNX for the browser demo (needs: pip install onnx onnxruntime).

    python src/export_onnx.py --ckpt results/exp1/model_fp16.pt --out demo/model/clothes.onnx

The weights are stored as fp16, which halves the download, and are cast to float32 when the model loads.
So the file runs on any device, including those without fp16 support. Input: 1x3x512x512 float32, normalized
like in infer.py. Output: 1x11x512x512 logits.
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from model import load_checkpoint


def store_weights_as_fp16(model):
    """Replace every large float32 weight with an fp16 one followed by a Cast to float32."""
    graph, casts = model.graph, []
    for init in graph.initializer:
        if init.data_type != TensorProto.FLOAT or np.prod(init.dims) < 64:
            continue
        name = init.name
        half = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), name + "_fp16")
        init.CopyFrom(half)
        casts.append(helper.make_node("Cast", [name + "_fp16"], [name], to=TensorProto.FLOAT, name=name + "_cast"))
    nodes = casts + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/exp1/model_fp16.pt")
    ap.add_argument("--out", default="demo/model/clothes.onnx")
    a = ap.parse_args()

    model, ck = load_checkpoint(a.ckpt, torch.device("cpu"))
    model = model.float()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    x = torch.randn(1, 3, ck["size"], ck["size"])
    torch.onnx.export(model, x, str(out), input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False)
    onnx_model = store_weights_as_fp16(onnx.load(str(out)))
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(out))

    import onnxruntime as ort
    got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
    with torch.inference_mode():
        want = model(x).numpy()
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB, classes {ck['class_names']}")
    print(f"largest logit difference from PyTorch: {np.abs(got - want).max():.1e}, "
          f"same label on {(got.argmax(1) == want.argmax(1)).mean():.3%} of pixels")


if __name__ == "__main__":
    main()
