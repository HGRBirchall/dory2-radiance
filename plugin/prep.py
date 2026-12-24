"""Fold Dory 2.0's loop conditioning into per-(loops, loop) tables and write a checkpoint
the Radiance dory2 plugin converts. usage: prep.py SRC DST"""
import json, os, struct, sys
import numpy as np
src, dst = sys.argv[1:3]
os.makedirs(dst, exist_ok=True)
idx = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
hdr, base = {}, {}
for f in sorted(set(idx.values())):
    with open(f"{src}/{f}", "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        j = json.loads(h.read(n)); j.pop("__metadata__", None)
    mm = np.memmap(f"{src}/{f}", np.uint8, "r")
    for k, v in j.items(): hdr[k] = v; base[k] = (mm, 8 + n)
def raw(k):
    mm, b = base[k]; s, e = hdr[k]["data_offsets"]; return mm[b + s:b + e]
def f32(k):
    v = hdr[k]; r = raw(k)
    if v["dtype"] == "BF16": a = (np.frombuffer(r.tobytes(), "<u2").astype(np.uint32) << 16).view(np.float32)
    elif v["dtype"] == "F32": a = np.frombuffer(r.tobytes(), "<f4")
    else: raise SystemExit(f"{k}: {v['dtype']}")
    return a.reshape(v["shape"]).astype(np.float64)
cfg = json.load(open(f"{src}/config.json"))
C, ML = cfg["loop_conditioning_hidden_size"], cfg["loop_conditioning_max_loops"]
nin, nrec, nout = cfg["n_input_layers"], cfg["n_recurrent_layers"], cfg["n_output_layers"]
half = C // 2
freq = np.exp(np.arange(half) * -np.log(100.0) / half)
emb = lambda v: np.concatenate([np.cos(freq * 100 * v), np.sin(freq * 100 * v)])
m = "model."
lin = lambda n, x: f32(n + ".weight") @ x + f32(n + ".bias")
def cond(k, K):
    x = lin(m + "loop_conditioner.mlp.0", np.concatenate([emb((k + 1) / K), emb(min(K, ML) / ML)]))
    return lin(m + "loop_conditioner.mlp.2", x / (1 + np.exp(-x)))
rows = [(K, k) for K in range(1, ML + 1) for k in range(K)]      # row (K-1)K/2 + k
cs = np.stack([cond(k, K) for K, k in rows], 1)                  # [C, R]
tab = lambda n: (f32(n + ".weight") @ cs).T + f32(n + ".bias")    # [R, n]
out = {}
drop = ("loop_conditioning.beta_head", "loop_conditioning.gamma_head", "loop_conditioning.gate_head",
        "loop_conditioning.adapter_gate", "loop_conditioner.", "loop_seam.", "state_update.base_alpha_raw", "state_update.proj.bias")
for k in hdr:
    if any(d in k for d in drop): continue
    out[k] = (hdr[k]["dtype"], hdr[k]["shape"], raw(k))
def put(n, a): out[n] = ("F32", list(a.shape), np.ascontiguousarray(a, "<f4").view(np.uint8).reshape(-1))
for l in range(nin, nin + nrec + nout):
    p = f"{m}layers.{l}.loop_conditioning."
    put(p + "gain", f32(f"{m}layers.{l}.norm.weight") * (1 + tab(p + "gamma_head")))
    put(p + "shift", tab(p + "beta_head"))
    put(p + "gate", 1 + tab(p + "gate_head"))
    put(p + "adapter", tab(p + "adapter_gate"))
s = m + "loop_seam."
put(m + "seam.gain", f32(s + "entry_norm.weight") * (1 + tab(s + "entry_gamma")))
put(m + "seam.shift", tab(s + "entry_beta"))
put(m + "seam.mix", tab(s + "input_mix"))
first = np.array([1.0 if k == 0 else 0.0 for K, k in rows])[:, None]
a = f32(m + "state_update.base_alpha_raw")
put(m + "seam.coef", np.logaddexp(0, a) * (tab(s + "exit_gate") + first))
put(m + "seam.bias", f32(m + "state_update.proj.bias"))
off, h = 0, {}
for k, (dt, sh, b) in out.items():
    h[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(b)]}; off += len(b)
hj = json.dumps(h).encode(); hj += b" " * (-len(hj) % 8)
with open(f"{dst}/model.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(hj))); f.write(hj)
    for k, (dt, sh, b) in out.items(): f.write(b)
cfg["rope_theta"] = 10000.0       # unused (no positions); the engine requires a value
json.dump(cfg, open(f"{dst}/config.json", "w"), indent=1)
for f in ("generation_config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
    open(f"{dst}/{f}", "wb").write(open(f"{src}/{f}", "rb").read())
print(len(out), "tensors", off / 1e9, "GB; gate range", min(float(np.frombuffer(out[k][2].tobytes(), "<f4").min()) for k in out if k.endswith(".gate")))
