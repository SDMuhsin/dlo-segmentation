"""Score 3-way checkpoints on the students' 20 annotated real frames.

Input: data/real_model_comparison_20_frames 1.zip, 20 PNGs of 4 panels each
(640 px wide: original | ground truth | previous | current), a title bar on top.
Ground truth and the stored predictions are alpha-blended overlays (wire green,
connector red) on the original panel. Masks are recovered from the per-pixel
change against the original: green if the green channel rose more than the red
channel, red otherwise.

Modes:
    panels              score the stored previous/current predictions against GT
    NAME=ckpt [...]     run checkpoints on the original panel and score them
Preprocessing for checkpoints: --prep stretch (default, whole panel resized to
640x480, as the stored predictions cover the whole frame) or crop (centre-crop to
4:3, the infer_video_rgb_only convention; pixels outside the crop count as bg).
"""

import argparse
import glob
import json
import os
import re
import sys
import zipfile

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ZIP = os.path.join(ROOT, "data", "real_model_comparison_20_frames 1.zip")
HEADER = 43
PW = 640
CHANGE_THR = 6


def load_frames(zip_path=ZIP):
    frames = {}
    with zipfile.ZipFile(zip_path) as z:
        for n in sorted(z.namelist()):
            if n.lower().endswith(".png") and not n.startswith("__MACOSX"):
                buf = np.frombuffer(z.read(n), np.uint8)
                frames[os.path.splitext(os.path.basename(n))[0]] = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return frames


def panel(im, k):
    return im[HEADER:, k * PW:(k + 1) * PW]


def recover_mask(orig, over):
    """Label map (0 bg, 1 wire, 2 connector) from an overlay panel."""
    d = over.astype(np.int16) - orig.astype(np.int16)
    changed = np.abs(d).max(2) > CHANGE_THR
    green = d[:, :, 1] > d[:, :, 2]
    out = np.zeros(orig.shape[:2], np.uint8)
    out[changed & green] = 1
    out[changed & ~green] = 2
    return out


def confusion(pred, gt, n=3):
    return np.bincount(gt.ravel().astype(np.int64) * n + pred.ravel(), minlength=n * n).reshape(n, n)


def metrics(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1)
    return {
        "iou_bg": iou[0], "iou_wire": iou[1], "iou_conn": iou[2], "miou": float(iou.mean()),
        "conn_precision": tp[2] / max(tp[2] + fp[2], 1), "conn_recall": tp[2] / max(tp[2] + fn[2], 1),
        "wire_precision": tp[1] / max(tp[1] + fp[1], 1), "wire_recall": tp[1] / max(tp[1] + fn[1], 1),
    }


def preprocess(bgr, prep):
    if prep == "stretch":
        return cv2.resize(bgr, (640, 480), interpolation=cv2.INTER_LINEAR), None
    h, w = bgr.shape[:2]
    nw = int(round(h * 640 / 480))
    x0 = (w - nw) // 2
    return cv2.resize(bgr[:, x0:x0 + nw], (640, 480), interpolation=cv2.INTER_LINEAR), (x0, nw)


@torch.no_grad()
def run_model(model, bgr, prep, device):
    from gen_rgb_only_sota_gifs import predict
    x, crop = preprocess(bgr, prep)
    p = predict(model, x, device).astype(np.uint8)
    h, w = bgr.shape[:2]
    if crop is None:
        return cv2.resize(p, (w, h), interpolation=cv2.INTER_NEAREST)
    x0, nw = crop
    out = np.zeros((h, w), np.uint8)
    out[:, x0:x0 + nw] = cv2.resize(p, (nw, h), interpolation=cv2.INTER_NEAREST)
    return out


def score(preds, gts):
    cm = sum(confusion(preds[k], gts[k]) for k in gts)
    res = metrics(cm)
    per_video = {}
    for k in gts:
        v = k.split("_")[0]
        per_video[v] = per_video.get(v, 0) + confusion(preds[k], gts[k])
    res["per_video_iou_conn"] = {v: float(metrics(c)["iou_conn"]) for v, c in per_video.items()}
    res["per_video_conn_gt_px"] = {v: int(c[2].sum()) for v, c in per_video.items()}
    return res


def fmt(name, r):
    return (f"{name:28s} con {r['iou_conn']:.3f} wire {r['iou_wire']:.3f} mIoU {r['miou']:.3f} "
            f"| con P {r['conn_precision']:.3f} R {r['conn_recall']:.3f} "
            f"| wire P {r['wire_precision']:.3f} R {r['wire_recall']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help="NAME=checkpoint.pth")
    ap.add_argument("--prep", choices=("stretch", "crop"), default="stretch")
    ap.add_argument("--out", default=None, help="json output path")
    ap.add_argument("--panels-dir", default=None, help="save 4-panel PNGs (orig|GT|pred per model)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    frames = load_frames()
    origs = {k: panel(v, 0) for k, v in frames.items()}
    gts = {k: recover_mask(origs[k], panel(v, 1)) for k, v in frames.items()}
    results = {}
    for idx, nm in ((2, "previous_panel"), (3, "current_panel")):
        preds = {k: recover_mask(origs[k], panel(v, idx)) for k, v in frames.items()}
        results[nm] = score(preds, gts)
        print(fmt(nm, results[nm]))
    allpreds = {}
    if a.models:
        from gen_rgb_only_sota_gifs import load_model
        dev = torch.device(a.device)
        for spec in a.models:
            name, ck = spec.split("=", 1)
            m = load_model(ck, dev)
            preds = {k: run_model(m, origs[k], a.prep, dev) for k in origs}
            allpreds[name] = preds
            results[name] = score(preds, gts)
            print(fmt(name, results[name]))
            print("   per-video conn IoU:", {v: round(x, 3) for v, x in sorted(results[name]["per_video_iou_conn"].items())})
            del m
            torch.cuda.empty_cache()
    if a.panels_dir and allpreds:
        os.makedirs(a.panels_dir, exist_ok=True)
        col = np.array([[0, 0, 0], [0, 255, 0], [0, 0, 255]], np.float32)

        def ov(o, m):
            o = o.astype(np.float32)
            f = m > 0
            o[f] = 0.4 * o[f] + 0.6 * col[m[f]]
            return o.astype(np.uint8)
        for k in origs:
            row = [origs[k], ov(origs[k], gts[k])] + [ov(origs[k], p[k]) for p in allpreds.values()]
            cv2.imwrite(os.path.join(a.panels_dir, f"{k}.png"), np.concatenate(row, 1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1, default=float)


if __name__ == "__main__":
    main()
