# -*- coding: utf-8 -*-
"""从源头重转换：谐波真值 + 相似旋律轮廓注入。

流程（全曲一次转换，不做 PSOLA、不做事后搬移）：
  1. 谐振估计 harmonic_f0：RMVPE 只产生候选，1~3 次谐波决定选哪个
     （能把 361Hz 的 RMVPE 读数纠正成音频里真实存在的 467Hz）
  2. 找出 RMVPE 与 harmonic_f0 相差 >200c 且持续 >=0.3s 的窗口
     —— 这些就是 RMVPE 4:3 盲区
  3. 对每个窗口调用 QC 模块的 contour_fill：从全曲找时长/轮廓最接近的
     相似旋律声段，借用其绝对 F0 曲线（鸟之诗上验证过的机制）
  4. 把这条 F0 曲线注入 RVC 的 get_f0，整曲重新转换一次

用法:
  runtime/python.exe -I tools/convert_similar_melody.py \
      --source RVC输入人声.wav --out 新翻唱.wav --model mako.pth
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cents(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1200.0 * np.log2(np.maximum(a, 1e-6) / np.maximum(b, 1e-6))


def find_windows(h, r, thr=200.0, min_len=30, merge_gap=30):
    n = min(len(h), len(r))
    d = np.zeros(n)
    m = (h[:n] > 0) & (r[:n] > 0)
    d[m] = np.abs(cents(h[:n][m], r[:n][m]))
    bad = d > thr
    segs, i = [], 0
    while i < n:
        if not bad[i]:
            i += 1
            continue
        j = i
        while j < n and bad[j]:
            j += 1
        if j - i >= min_len:
            segs.append([i, j])
        i = j
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] <= merge_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged


def main():
    os.environ.setdefault("RVC_CUDA_GRAPH", "0")
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="RVC 输入人声（分离轨）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="mako.pth")
    ap.add_argument("--rvc-root", default=HERE)
    ap.add_argument("--f0-out", default="")
    ap.add_argument("--report", default="")
    ap.add_argument("--thr", type=float, default=200.0)
    a = ap.parse_args()

    rvc = os.path.abspath(a.rvc_root)
    pf = load("pf_sm", os.path.join(rvc, "pitchfix", "pitchfix.py"))
    hf = load("hf_sm", os.path.join(rvc, "pitchfix", "harmonic_f0.py"))
    qc = load("qc_sm", os.path.join(rvc, "qc_patch", "qc_f0patch.py"))

    SR = 44100
    x, sr = sf.read(a.source, dtype="float32", always_2d=True)
    x = np.ascontiguousarray(x.mean(1))
    import librosa
    x16 = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x.copy()
    print("[sm] F0 (RMVPE) ...", flush=True)
    r = np.asarray(pf.estimate_cover_f0(x16, rvc, device="cuda"), dtype=float)
    print("[sm] F0 (harmonic) ...", flush=True)
    h = hf.estimate(x16, r)
    n = min(len(h), len(r))
    h, r = h[:n], r[:n]

    wins = find_windows(h, r, thr=a.thr)
    print("[sm] RMVPE/harmonic 冲突窗口 %d 个: %s"
          % (len(wins), ", ".join("%.2f-%.2f" % (s * 0.01, e * 0.01)
                                  for s, e in wins)), flush=True)

    target = h.copy()
    fills = []
    for s, e in wins:
        w0, w1 = s * 0.01, e * 0.01
        # 相似旋律轮廓：借用全曲里时长与轮廓最接近、绝对音高相差 <200c 的声段
        fill = qc.contour_fill(h, w0, w1, ORIG_F0=r)
        target[s:e] = np.where(fill > 0, fill, target[s:e])
        fills.append({"t0": round(w0, 2), "t1": round(w1, 2),
                      "median": round(float(np.median(fill[fill > 0])) if (fill > 0).any() else 0, 1)})

    if a.f0_out:
        np.save(a.f0_out, target)
    if a.report:
        json.dump({"source": a.source, "windows": fills,
                   "changed_pct": round(100 * float((np.abs(cents(target, r)) > 100).mean()), 2)},
                  open(a.report, "w", encoding="utf8"), ensure_ascii=False, indent=2)

    # ---- 整曲一次转换，注入 target ----
    sys.argv = [sys.argv[0]]
    os.environ["weight_root"] = os.path.join(rvc, "assets", "weights")
    os.environ["index_root"] = os.path.join(rvc, "logs")
    os.environ["rmvpe_root"] = os.path.join(rvc, "assets", "rmvpe")
    os.chdir(rvc)
    sys.path.insert(0, rvc)
    import types
    sys.modules.setdefault("webui", types.ModuleType("webui"))
    from configs.config import Config
    from infer.vc.modules import VC
    vc = VC(Config())
    vc.get_vc(a.model)

    orig_get_f0 = vc.pipeline.get_f0
    pad_frames = vc.pipeline.t_pad // 160
    f0_min = 1127 * np.log(1 + 50 / 700)
    f0_max = 1127 * np.log(1 + 1100 / 700)

    def patched_get_f0(x, p_len, f0_up_key, f0_method):
        _, f0bak = orig_get_f0(x, p_len, f0_up_key, f0_method)
        inj = f0bak.copy()
        for i in range(p_len):
            k = i - pad_frames
            if 0 <= k < len(target) and target[k] > 0:
                inj[i] = target[k] * (2 ** (f0_up_key / 12))
        fm = 1127 * np.log1p(inj / 700)
        fm[fm > 0] = (fm[fm > 0] - f0_min) * 254 / (f0_max - f0_min) + 1
        fm[fm <= 1] = 1
        fm[fm > 255] = 255
        return np.rint(fm).astype(np.int32), inj.astype(np.float32)

    tmp = os.path.join(os.path.dirname(a.out), "_sm_seg.wav")
    sf.write(tmp, x, SR, subtype="FLOAT")
    vc.pipeline.get_f0 = patched_get_f0
    try:
        info, out = vc.vc_single(0, tmp, 0, "rmvpe", "", 0.5, 0, 0.33, 0.33)
    finally:
        vc.pipeline.get_f0 = orig_get_f0
    if out is None or out[0] is None:
        raise SystemExit("[sm] conversion failed: %s" % str(info)[:300])
    sr_out, data = out
    data = np.asarray(data)
    if data.dtype != np.float32:
        data = data.astype(np.float32) / 32768.0
    if sr_out != SR:
        data = librosa.resample(data, orig_sr=int(sr_out), target_sr=SR)
    sf.write(a.out, data, SR, subtype="FLOAT")
    print("[sm] written %s (%.1fs)" % (a.out, len(data) / SR), flush=True)


if __name__ == "__main__":
    main()
