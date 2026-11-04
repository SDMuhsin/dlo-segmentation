"""Evaluate a 3-way (bg/wire/connector) SegFormer checkpoint on the 20 real eval frames.

Data: data/real_eval_20frames/data/real_eval/{images_raw,masks_3class}
  20 PNGs, 1280x720, 10 videos x 2 frames; mask uint8 0=bg 1=wire 2=connector.
EVALUATION ONLY. Never train or tune on these frames.

Preprocessing (identical to the archive's own eval_real_3way.py, so numbers are
comparable): BGR->RGB, whole frame bilinear-resized (stretch, no crop) 1280x720 ->
640x480, /255, ImageNet mean/std, fp16 autocast, argmax, no TTA. GT is
nearest-resized to 640x480 and scored there (default --res lowres). With
--res full the logits-argmax prediction is nearest-upsampled to 720x1280 and scored
against the original GT (slightly stricter on thin wires).

Usage: python src/eval_real_eval20.py --ckpt X.pth --out out.json [--overlays DIR]
       [--res lowres|full] [--device cuda:1] [--arch BACKBONE]
Output JSON: pooled/per_video/per_frame IoU (bg, wire, connector), mIoU,
connector precision/recall (+wire P/R), pooled confusion matrix (rows=GT).
"""
import argparse, json, os, sys
import cv2, numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "real_eval_20frames", "data", "real_eval")
W, H = 640, 480


def cm_of(gt, pr):
    return np.bincount(gt.astype(np.int64).ravel() * 3 + pr.astype(np.int64).ravel(), minlength=9).reshape(3, 3)


def metrics(cm):
    tp = np.diag(cm).astype(float); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1)
    return {"iou_bg": iou[0], "iou_wire": iou[1], "iou_conn": iou[2], "miou": iou.mean(),
            "conn_precision": tp[2] / max(tp[2] + fp[2], 1), "conn_recall": tp[2] / max(tp[2] + fn[2], 1),
            "wire_precision": tp[1] / max(tp[1] + fp[1], 1), "wire_recall": tp[1] / max(tp[1] + fn[1], 1)}


def load_data(data=DATA):
    names = sorted(f for f in os.listdir(os.path.join(data, "images_raw")) if f.endswith(".png"))
    ims = {n[:-4]: cv2.imread(os.path.join(data, "images_raw", n)) for n in names}
    gts = {n[:-4]: cv2.imread(os.path.join(data, "masks_3class", n), 0) for n in names}
    return ims, gts


@torch.no_grad()
def predict_frames(model, ims, device, res="lowres"):
    from gen_rgb_only_sota_gifs import RGB_MEAN, RGB_STD
    out = {}
    for k, im in ims.items():
        x = cv2.resize(im, (W, H), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].copy()
        t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device).float() / 255.0
        t = (t - RGB_MEAN.to(device)) / RGB_STD.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=str(device).startswith("cuda")):
            lg = model(t).float()
        p = lg.argmax(1)[0].cpu().numpy().astype(np.uint8)
        if res == "full":
            p = cv2.resize(p, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        out[k] = p
    return out


def score(preds, gts, res="lowres"):
    cms, vid = {}, {}
    for k in gts:
        g = gts[k] if res == "full" else cv2.resize(gts[k], (W, H), interpolation=cv2.INTER_NEAREST)
        cms[k] = cm_of(g, preds[k]); vid[k.split("_")[0]] = vid.get(k.split("_")[0], 0) + cms[k]
    tot = sum(cms.values())
    r = {"pooled": metrics(tot), "per_video": {v: metrics(c) for v, c in sorted(vid.items())},
         "per_frame": {k: metrics(c) for k, c in cms.items()}}
    r["pooled"]["confusion_rows_gt_cols_pred"] = tot.tolist()
    return r


def save_overlays(d, ims, gts, preds):
    os.makedirs(d, exist_ok=True)
    col = np.array([[0, 0, 0], [0, 255, 0], [0, 0, 255]], np.float32)  # BGR: wire green, conn red
    def ov(o, m):
        m = cv2.resize(m, (o.shape[1], o.shape[0]), interpolation=cv2.INTER_NEAREST)
        o = o.astype(np.float32); f = m > 0; o[f] = 0.4 * o[f] + 0.6 * col[m[f]]; return o.astype(np.uint8)
    for k in ims:
        row = np.concatenate([ims[k], ov(ims[k], gts[k]), ov(ims[k], preds[k])], 1)
        cv2.imwrite(os.path.join(d, k + ".png"), cv2.resize(row, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))


def fmt(r):
    p = r["pooled"]
    return (f"con {p['iou_conn']:.3f} wire {p['iou_wire']:.3f} bg {p['iou_bg']:.3f} mIoU {p['miou']:.3f} "
            f"| conP {p['conn_precision']:.3f} conR {p['conn_recall']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="checkpoint to run (omit with --pred-dir)")
    ap.add_argument("--pred-dir", default=None,
                    help="score pre-computed masks instead of running a model: directory with <frame>.png uint8 {0,1,2} "
                         "(640x480 or 1280x720; e.g. written by src/infer_ens_tta.py)")
    ap.add_argument("--arch", default=None, help="backbone override (default: from ckpt config)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overlays", default=None)
    ap.add_argument("--res", choices=("lowres", "full"), default="lowres")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    ims, gts = load_data()
    if a.pred_dir:
        preds = {}
        for k, im in ims.items():
            p = cv2.imread(os.path.join(a.pred_dir, k + ".png"), 0)
            assert p is not None, f"missing prediction {k}.png in {a.pred_dir}"
            tgt = (im.shape[1], im.shape[0]) if a.res == "full" else (W, H)
            if (p.shape[1], p.shape[0]) != tgt:
                p = cv2.resize(p, tgt, interpolation=cv2.INTER_NEAREST)
            preds[k] = p.astype(np.uint8)
        src = a.pred_dir
    else:
        assert a.ckpt, "--ckpt or --pred-dir required"
        from gen_rgb_only_sota_gifs import load_model, BACKBONE_DEFAULT
        dev = torch.device(a.device)
        model = load_model(a.ckpt, dev, a.arch or BACKBONE_DEFAULT)
        preds = predict_frames(model, ims, dev, a.res)
        src = a.ckpt
    r = score(preds, gts, a.res); r["checkpoint"] = src; r["res"] = a.res
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(r, open(a.out, "w"), indent=1, default=float)
    if a.overlays:
        save_overlays(a.overlays, ims, gts, preds)
    print(fmt(r))
    print("per-video conn IoU:", {v: round(float(m["iou_conn"]), 3) for v, m in r["per_video"].items()})


if __name__ == "__main__":
    main()
