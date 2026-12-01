"""Interpretability study, step 3: frozen features of PERTURBED paintings (GPU; the artemis-gpu environment).

The models, weights, preprocessing and precision are exactly those of notebook 02B of the published paper:
images whose long side exceeds 2048 px are downscaled (bicubic), then resized to the model's square input
without keeping the aspect ratio (bicubic), normalised with the model's own mean/std, fp16 (bf16 for DINOv3),
L2-normalised, stored as float16.

The perturbation is applied to the resized S x S image (S = model input size), so that its strength is the same
for every model relative to the image (blur radius scales with S / 224):
  none        no perturbation (reference; must reproduce the stored features, cosine > 0.99)
  gray        grayscale (ITU-R 601 luminance, copied to the three channels)          -> is COLOUR needed?
  blur1/2/4   Gaussian blur, sigma = 1, 2, 4 px at 224 px                           -> is fine TEXTURE needed?
  shuffle4/8/16  the image is cut into a g x g grid of tiles that are shuffled      -> is global COMPOSITION
                 (fixed permutation per painting, seeded by its file name)             needed? (colour and local
                                                                                        texture are kept)
Each image is read once; all conditions are encoded from it (one "view" per condition).

Output  cache/embeddings/gpu/perturb/wikiart_<model>_perturb.npy  (N, C, D) float16, conditions in the order above
        ..._index.parquet (filename, load_ok), ..._info.json
        Written in chunks; if interrupted, running the same command again resumes.

Usage (Anaconda Prompt, artemis-gpu environment, ARTEMIS folder):
    python interpretability/interp06_perturb_extract.py --model dinov2_vitl14 --pilot 300   # timing + check, ~2 min
    python interpretability/interp06_perturb_extract.py --model siglip2_so400m            # all 65,998 paintings
    python interpretability/interp06_perturb_extract.py --model dinov2_vitl14,convnext_l_in22k   # several models in turn
    python interpretability/interp06_perturb_extract.py --model all                       # the nine models in turn
"""
import argparse
import hashlib
import json
import os
import time
import warnings
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile, ImageFilter

warnings.filterwarnings("ignore")
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MODELS = {  # identical to notebook 02B
    "clip_vitl14": dict(kind="open_clip", arch="ViT-L-14", pretrained="openai", mean=CLIP_MEAN, std=CLIP_STD),
    "clip_vith14": dict(kind="open_clip", arch="ViT-H-14", pretrained="laion2b_s32b_b79k", mean=CLIP_MEAN,
                        std=CLIP_STD),
    "siglip2_so400m": dict(kind="timm", name="vit_so400m_patch16_siglip_384.v2_webli", input_size=384,
                           mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    "siglip2_so400m_224": dict(kind="timm", name="vit_so400m_patch14_siglip_224.v2_webli", input_size=224,
                               mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    "dinov2_vitl14": dict(kind="timm", name="vit_large_patch14_dinov2.lvd142m", mean=IMNET_MEAN, std=IMNET_STD),
    "dinov3_vitl16": dict(kind="timm", name="vit_large_patch16_dinov3.lvd1689m", input_size=256, dtype="bf16",
                          mean=IMNET_MEAN, std=IMNET_STD, kwargs=dict(global_pool="token")),
    "convnext_l_in22k": dict(kind="timm", name="convnext_large.fb_in22k", input_size=224, img_size_kw=False,
                             mean=IMNET_MEAN, std=IMNET_STD),
    "convnext_l_clip": dict(kind="timm", name="convnext_large_mlp.clip_laion2b_augreg", input_size=256,
                            img_size_kw=False, mean=CLIP_MEAN, std=CLIP_STD),
    "convnext_l_clip_320": dict(kind="timm", name="convnext_large_mlp.clip_laion2b_ft_320", input_size=320,
                                img_size_kw=False, mean=CLIP_MEAN, std=CLIP_STD),
}
ORDER = ["dinov2_vitl14", "convnext_l_in22k", "dinov3_vitl16", "clip_vitl14", "convnext_l_clip",
         "convnext_l_clip_320", "siglip2_so400m_224", "clip_vith14", "siglip2_so400m"]
CONDS = ["none", "gray", "blur1", "blur2", "blur4", "shuffle4", "shuffle8", "shuffle16"]
MAX_SIDE = 2048


# ---------------------------------------------------------------- perturbations
def shuffle_tiles(a, g, seed):
    S = a.shape[0]
    edges = np.linspace(0, S, g + 1).round().astype(int)
    if len(set(np.diff(edges))) != 1:                      # tiles must be equal for a clean permutation
        raise ValueError(f"input size {S} is not divisible by {g}")
    t = S // g
    tiles = a.reshape(g, t, g, t, 3).transpose(0, 2, 1, 3, 4).reshape(g * g, t, t, 3)
    perm = np.random.default_rng(seed).permutation(g * g)
    return tiles[perm].reshape(g, g, t, t, 3).transpose(0, 2, 1, 3, 4).reshape(S, S, 3)


def make_views(img, S, name, conds):
    """img: PIL RGB after the 2048 px limit -> (C, S, S, 3) uint8, one view per condition."""
    base = img.resize((S, S), Image.BICUBIC)
    a = np.asarray(base, dtype=np.uint8)
    seed = zlib.crc32(name.encode("utf-8"))
    out = []
    for c in conds:
        if c == "none":
            out.append(a)
        elif c == "gray":
            out.append(np.repeat(np.asarray(base.convert("L"), dtype=np.uint8)[..., None], 3, axis=2))
        elif c.startswith("blur"):
            r = float(c[4:]) * S / 224
            out.append(np.asarray(base.filter(ImageFilter.GaussianBlur(radius=r)), dtype=np.uint8))
        elif c.startswith("shuffle"):
            out.append(shuffle_tiles(a, int(c[7:]), seed))
        else:
            raise ValueError(c)
    return np.stack(out)


def load(path, name, S, conds):
    try:
        img = Image.open(path).convert("RGB")
        if max(img.size) > MAX_SIDE:
            img.thumbnail((MAX_SIDE, MAX_SIDE), Image.BICUBIC)
        return make_views(img, S, name, conds)
    except Exception:
        return None


def iter_loaded(items, S, conds, threads):
    ex = ThreadPoolExecutor(threads)
    dq, nxt, ahead = deque(), 0, threads * 4

    def fill():
        nonlocal nxt
        while nxt < len(items) and len(dq) < ahead:
            p, n = items[nxt]
            dq.append(ex.submit(load, p, n, S, conds))
            nxt += 1
    fill()
    try:
        while dq:
            f = dq.popleft()
            fill()
            yield f.result()
    finally:
        ex.shutdown(wait=False)


# ---------------------------------------------------------------- model (as in notebook 02B)
def load_model(spec, S, device, torch):
    if spec["kind"] == "open_clip":
        import open_clip
        m, _, _ = open_clip.create_model_and_transforms(spec["arch"], pretrained=spec["pretrained"])
        enc = m.encode_image
    else:
        import timm
        kw = dict(spec.get("kwargs", {}))
        if spec.get("img_size_kw", True):
            kw["img_size"] = S
        m = timm.create_model(spec["name"], pretrained=True, num_classes=0, **kw)
        enc = m
    m = m.to(device).eval()
    want = spec.get("dtype", "fp16") if device.type == "cuda" else "fp32"
    if want == "bf16" and not torch.cuda.is_bf16_supported():
        want = "fp32"
    cdt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[want]
    if cdt != torch.float32:
        m = m.to(cdt)
    return m, enc, cdt


def run_model(mname, a, root, files, torch, device):
    spec = MODELS[mname]
    S = spec.get("input_size", 224)
    conds = CONDS
    out_dir = root / "cache" / "embeddings" / "gpu" / "perturb"
    chunk_dir = out_dir / "_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    names = files
    if a.pilot:
        idx = np.sort(np.random.default_rng(0).choice(len(files), size=min(a.pilot, len(files)), replace=False))
        names = [files[i] for i in idx]
    items = [(str(root / "data" / "wikiart" / n), n) for n in names]
    N = len(items)
    tag = f"wikiart_{mname}_perturb" + (f"_pilot{a.pilot}" if a.pilot else "")
    print(f"\n=== {mname}: input {S} px, {len(conds)} conditions, {N:,} paintings  ->  {tag}", flush=True)
    model, encode, cdt = load_model(spec, S, device, torch)
    mean = torch.tensor(spec["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(spec["std"], device=device).view(1, 3, 1, 1)
    C = len(conds)

    @torch.inference_mode()
    def encode_batch(arrs):
        x = torch.from_numpy(np.concatenate(arrs, axis=0)).to(device)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - mean) / std
        if cdt != torch.float32:
            x = x.to(cdt)
        f = encode(x).float()
        if not torch.isfinite(f).all():
            raise FloatingPointError(f"{mname}: NaN/Inf")
        f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return f.view(len(arrs), C, -1).cpu().numpy()

    probe = next(v for v in (load(p, n, S, conds) for p, n in items) if v is not None)
    D = encode_batch([probe]).shape[-1]
    t0 = time.time()
    n_chunks = (N + a.chunk - 1) // a.chunk
    for k in range(n_chunks):
        lo, hi = k * a.chunk, min(N, (k + 1) * a.chunk)
        h = hashlib.md5("\n".join(names[lo:hi]).encode("utf-8")).hexdigest()[:8]
        cf = chunk_dir / f"{tag}_{k:04d}_{h}.npz"
        if cf.exists():
            continue
        feats = np.zeros((hi - lo, C, D), np.float16)
        ok = np.zeros(hi - lo, bool)
        buf, bi = [], []
        for j, arr in enumerate(iter_loaded(items[lo:hi], S, conds, a.threads)):
            if arr is None:
                continue
            buf.append(arr)
            bi.append(j)
            if len(buf) == a.batch:
                feats[bi] = encode_batch(buf).astype(np.float16)
                ok[bi] = True
                buf, bi = [], []
        if buf:
            feats[bi] = encode_batch(buf).astype(np.float16)
            ok[bi] = True
        np.savez(cf, feats=feats, ok=ok)
        el = time.time() - t0
        print(f"  chunk {k + 1}/{n_chunks}  {hi:,}/{N:,} paintings  {el / 60:5.1f} min", flush=True)
    sec = time.time() - t0
    # merge
    F = np.lib.format.open_memmap(out_dir / f"{tag}.npy", mode="w+", dtype=np.float16, shape=(N, C, D))
    ok_all = np.zeros(N, bool)
    for k in range(n_chunks):
        lo, hi = k * a.chunk, min(N, (k + 1) * a.chunk)
        h = hashlib.md5("\n".join(names[lo:hi]).encode("utf-8")).hexdigest()[:8]
        with np.load(chunk_dir / f"{tag}_{k:04d}_{h}.npz") as z:
            F[lo:hi] = z["feats"]
            ok_all[lo:hi] = z["ok"]
    F.flush()
    del F
    pd.DataFrame(dict(filename=names, load_ok=ok_all)).to_parquet(out_dir / f"{tag}_index.parquet", index=False)
    json.dump(dict(tag=tag, model=mname, input_size=S, conditions=conds,
                   blur="Gaussian, sigma = k * S / 224 px on the resized image",
                   shuffle="g x g equal tiles of the resized image, permutation seeded by crc32(filename)",
                   gray="PIL convert('L') (ITU-R 601 luma) copied to 3 channels",
                   preprocessing="as notebook 02B: 2048 px limit, bicubic squash to S x S, model mean/std",
                   compute_dtype=str(cdt), stored="float16, L2-normalised", n_images=N,
                   n_failed=int((~ok_all).sum()), torch=torch.__version__,
                   created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
              open(out_dir / f"{tag}_info.json", "w", encoding="utf-8"), indent=2)
    print(f"  written: {out_dir / (tag + '.npy')}  ({N:,} x {C} x {D}), unreadable: {int((~ok_all).sum())}")
    # check: the unperturbed view must reproduce the stored features of the paper
    stored_idx = root / "cache" / "embeddings" / "gpu" / f"wikiart_{mname}_full_index.parquet"
    if stored_idx.exists():
        ind = pd.read_parquet(stored_idx)
        fcol = "filename" if "filename" in ind.columns else ind.columns[0]
        rows = ind["embedding_index"].to_numpy() if "embedding_index" in ind.columns else np.arange(len(ind))
        pos = pd.Series(rows, index=ind[fcol].astype(str).to_numpy())
        St = np.load(root / "cache" / "embeddings" / "gpu" / f"wikiart_{mname}_full.npy", mmap_mode="r")
        Fn = np.load(out_dir / f"{tag}.npy", mmap_mode="r")
        sel = np.where(ok_all)[0][:500]
        a0 = np.asarray(Fn[sel, 0], np.float32)
        b0 = np.asarray(St[pos.reindex([names[i] for i in sel]).to_numpy().astype(int), 0], np.float32)
        cos = (a0 * b0).sum(1) / (np.linalg.norm(a0, axis=1) * np.linalg.norm(b0, axis=1))
        print(f"  check 'none' vs stored features: cosine min {cos.min():.4f}, mean {cos.mean():.4f} "
              f"({'OK' if cos.min() > 0.99 else 'MISMATCH, stop and report'})")
        for c in range(1, C):
            ac = np.asarray(Fn[sel, c], np.float32)
            print(f"    {conds[c]:10s} mean cosine to unperturbed: {(ac * a0).sum(1).mean():.3f}")
    per1000 = sec / max(N, 1) * 1000
    print(f"  time: {sec / 60:.1f} min ({per1000:.0f} s per 1,000 paintings); "
          f"full data set (65,998) would take about {per1000 * 66 / 3600:.1f} h", flush=True)
    del model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--model", required=True, help="one of the nine model names, several separated by commas, or 'all'")
    ap.add_argument("--pilot", type=int, default=0, help="number of random paintings for a quick test")
    ap.add_argument("--batch", type=int, default=8, help="paintings per batch (each gives 8 views)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=1024)
    a = ap.parse_args()
    import torch
    root = Path(a.root).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("PyTorch", torch.__version__, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU (slow)")
    files = pd.read_csv(root / "data" / "metadata" / "image_list.csv.gz")["filename"].astype(str).tolist()
    todo = ORDER if a.model == "all" else [m.strip() for m in a.model.split(",") if m.strip()]
    for m in todo:
        if m not in MODELS:
            raise SystemExit(f"unknown model {m}; choose from {', '.join(ORDER)} or all")
        run_model(m, a, root, files, torch, device)


if __name__ == "__main__":
    main()
