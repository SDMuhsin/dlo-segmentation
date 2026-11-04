"""Standalone 3-way (0=bg, 1=wire, 2=connector) SegFormer inference with optional checkpoint
ensembling and fixed test-time augmentation. Deployment script for the partner team.

Procedure (the one used to produce the reported real-frame numbers):
  * preprocessing = src/eval_real_eval20.py: BGR->RGB, whole frame bilinear-stretched to 640x480 (no crop),
    /255, ImageNet mean/std, fp16 autocast on CUDA
  * --tta: mean softmax over input scales {0.5, 0.75, 1.0} of the 640x480 frame x {identity, horizontal flip}
    (6 passes per model); the model wrapper always returns 480x640 logits so no resize of outputs is needed
  * several --ckpts: equal-weight mean of the per-model (TTA-averaged) softmax, then argmax
  * output masks are written at 640x480 unless --full-res, which nearest-upsamples to the input size

Usage:
  python src/infer_ens_tta.py --ckpts A.pth B.pth --tta --input <image|dir|video> --out out_dir [--overlays] [--device cuda:0]
Outputs: out_dir/<name>.png uint8 mask {0,1,2}; with --overlays also out_dir/overlay_<name>.png
(wire green, connector red); with --save-prob also out_dir/<name>_prob.npy (3xHxW float16 softmax).
"""
import argparse, os, sys
import cv2, numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
W, H = 640, 480
SCALES = (0.5, 0.75, 1.0)
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")
VID_EXT = (".mp4", ".avi", ".mkv", ".mov")


@torch.no_grad()
def softmax_pass(model, im_bgr, scale, flip, dev, mean, std):
    x = cv2.resize(im_bgr, (W, H), interpolation=cv2.INTER_LINEAR)
    if scale != 1.0:
        x = cv2.resize(x, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_LINEAR)
    x = x[:, :, ::-1]
    if flip:
        x = x[:, ::-1]
    t = torch.from_numpy(x.copy().transpose(2, 0, 1)).unsqueeze(0).to(dev).float() / 255.0
    t = (t - mean) / std
    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        lg = model(t).float()
    p = torch.softmax(lg, 1)[0]
    if flip:
        p = p.flip(-1)
    return p


@torch.no_grad()
def predict_prob(models, im_bgr, tta, dev, mean, std):
    """mean softmax (3,480,640) over models x TTA passes, on device."""
    cfgs = [(s, f) for s in SCALES for f in (False, True)] if tta else [(1.0, False)]
    acc = None
    for m in models:
        for s, f in cfgs:
            p = softmax_pass(m, im_bgr, s, f, dev, mean, std)
            acc = p if acc is None else acc + p
    return acc / (len(models) * len(cfgs))


def overlay(im_bgr, mask):
    col = np.array([[0, 0, 0], [0, 255, 0], [0, 0, 255]], np.float32)
    m = cv2.resize(mask, (im_bgr.shape[1], im_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    o = im_bgr.astype(np.float32); f = m > 0
    o[f] = 0.4 * o[f] + 0.6 * col[m[f]]
    return o.astype(np.uint8)


def iter_inputs(path, stride):
    if os.path.isdir(path):
        for n in sorted(os.listdir(path)):
            if n.lower().endswith(IMG_EXT):
                yield os.path.splitext(n)[0], cv2.imread(os.path.join(path, n), cv2.IMREAD_COLOR)
    elif path.lower().endswith(VID_EXT):
        cap = cv2.VideoCapture(path); i = 0
        base = os.path.splitext(os.path.basename(path))[0]
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % stride == 0:
                yield f"{base}_{i:06d}", fr
            i += 1
    else:
        yield os.path.splitext(os.path.basename(path))[0], cv2.imread(path, cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", nargs="+", required=True, help="one or more 3-class SegFormer .pth (equal-weight ensemble)")
    ap.add_argument("--tta", action="store_true", help="fixed TTA: scales {0.5,0.75,1.0} x hflip")
    ap.add_argument("--input", required=True, help="image file, directory of images, or video")
    ap.add_argument("--out", required=True, help="output directory for masks")
    ap.add_argument("--overlays", action="store_true")
    ap.add_argument("--save-prob", action="store_true", help="also save 3xHxW float16 softmax .npy")
    ap.add_argument("--full-res", action="store_true", help="write masks at input resolution (nearest) instead of 640x480")
    ap.add_argument("--stride", type=int, default=1, help="video frame stride")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    from gen_rgb_only_sota_gifs import load_model, RGB_MEAN, RGB_STD, BACKBONE_DEFAULT
    dev = torch.device(a.device)
    mean, std = RGB_MEAN.to(dev), RGB_STD.to(dev)
    models = [load_model(c, dev, BACKBONE_DEFAULT) for c in a.ckpts]
    os.makedirs(a.out, exist_ok=True)
    n = 0
    for name, im in iter_inputs(a.input, a.stride):
        if im is None:
            print("skip unreadable", name); continue
        p = predict_prob(models, im, a.tta, dev, mean, std)
        mask = p.argmax(0).to(torch.uint8).cpu().numpy()
        if a.full_res:
            mask = cv2.resize(mask, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(a.out, name + ".png"), mask)
        if a.overlays:
            cv2.imwrite(os.path.join(a.out, "overlay_" + name + ".png"), overlay(im, mask))
        if a.save_prob:
            np.save(os.path.join(a.out, name + "_prob.npy"), p.half().cpu().numpy())
        n += 1
    print(f"wrote {n} masks to {a.out} (models={len(models)}, tta={a.tta})")


if __name__ == "__main__":
    main()
