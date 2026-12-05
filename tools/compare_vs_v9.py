# -*- coding: utf-8 -*-
"""全曲逐个 F0 与参考成品（默认 一键校准成品_v9 的人声干声）比对。

每个方案跑完必须先过这一关：逐帧（10ms）比较候选翻唱人声与参考成品，
列出所有偏差超过阈值的连续段，给出总坏段时长与分布。

用法:
  python compare_vs_v9.py --candidate my_cover.wav
  python compare_vs_v9.py --candidate my_cover.wav --baseline old_cover.wav
  python compare_vs_v9.py --candidate my_cover.wav --ref other_ref.wav --thr 150
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import soundfile as sf

DEFAULT_REF = r"D:/20506/Documents/MakotoPet/产物区/一键校准_全曲人声_v9_1.wav"
DEFAULT_RVC = r"D:/20506/Documents/MakotoPet/release/RVC"


def load_pitchfix(rvc_root):
    p = os.path.join(rvc_root, "pitchfix", "pitchfix.py")
    spec = importlib.util.spec_from_file_location("pf_cmp", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def f0_of(path, pf, rvc_root):
    import librosa
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    return np.asarray(pf.estimate_cover_f0(x, rvc_root, device="cuda"), dtype=float)


def runs_over(f, ref, thr, min_frames):
    n = min(len(f), len(ref))
    dev = np.zeros(n)
    m = (f[:n] > 0) & (ref[:n] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        dev[m] = 1200 * np.log2(f[:n][m] / ref[:n][m])
    bad = m & (np.abs(dev) > thr)
    out, i = [], 0
    while i < n:
        if not bad[i]:
            i += 1
            continue
        j = i
        while j < n and bad[j]:
            j += 1
        if j - i >= min_frames:
            out.append((i * 0.01, j * 0.01, float(np.median(dev[i:j]))))
        i = j
    return out, dev, m, n


def summarize(f, ref, thr, min_frames):
    rs, dev, m, n = runs_over(f, ref, thr, min_frames)
    folded = np.mod(dev[m] + 600, 1200) - 600 if m.any() else np.zeros(0)
    return {
        "runs": rs,
        "common": int(m.sum()),
        "frames": n,
        "median_abs": float(np.median(np.abs(dev[m]))) if m.any() else 0.0,
        "le50": float(np.mean(np.abs(folded) <= 50)) if len(folded) else 0.0,
        "le100": float(np.mean(np.abs(folded) <= 100)) if len(folded) else 0.0,
        "bad200": float(np.mean(np.abs(folded) > 200)) if len(folded) else 0.0,
        "bad_sec": sum(e - s for s, e, _ in rs),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--ref", default=DEFAULT_REF)
    ap.add_argument("--baseline", default=None,
                    help="改动前的干声；用于区分『新引入的坏段』与『原本就有的坏段』")
    ap.add_argument("--thr", type=float, default=200.0)
    ap.add_argument("--min-frames", type=int, default=8)
    ap.add_argument("--rvc-root", default=DEFAULT_RVC)
    a = ap.parse_args()

    pf = load_pitchfix(a.rvc_root)
    print("[load] ref       = %s" % a.ref)
    ref = f0_of(a.ref, pf, a.rvc_root)
    print("[load] candidate = %s" % a.candidate)
    cand = f0_of(a.candidate, pf, a.rvc_root)
    cur = summarize(cand, ref, a.thr, a.min_frames)

    base = None
    if a.baseline:
        print("[load] baseline  = %s" % a.baseline)
        b = f0_of(a.baseline, pf, a.rvc_root)
        base = summarize(b, ref, a.thr, a.min_frames)

    print("\n===== 全曲 F0 比对结果 (阈值 %.0f cents, 最短 %d 帧) =====" % (a.thr, a.min_frames))
    print("共同有效帧 %d / %d" % (cur["common"], cur["frames"]))
    print("中位 |偏差|        %.1f cents" % cur["median_abs"])
    print("<=50c 一致率       %.1f%%" % (100 * cur["le50"]))
    print("<=100c 一致率      %.1f%%" % (100 * cur["le100"]))
    print("坏帧 >200c         %.2f%%" % (100 * cur["bad200"]))
    print("坏段               %d 段 / %.2fs" % (len(cur["runs"]), cur["bad_sec"]))

    if base is not None:
        def covered(r, runs):
            a, b = r[0], r[1]
            tot = 0.0
            for o in runs:
                ov = min(b, o[1]) - max(a, o[0])
                if ov > 0:
                    tot += ov
            return tot

        print("\n--- 与改动前对照（按区间覆盖长度判定，避免「部分修好」被误判为「新引入」）---")
        print("改动前坏段         %d 段 / %.2fs" % (len(base["runs"]), base["bad_sec"]))
        improved, partial, newbad = [], [], []
        for r in base["runs"]:
            d = r[1] - r[0]
            rem = covered(r, cur["runs"])
            if rem <= 0.01:
                improved.append((r, rem))
            elif rem < 0.5 * d:
                partial.append((r, rem))
        for r in cur["runs"]:
            d = r[1] - r[0]
            if covered(r, base["runs"]) < 0.5 * d:
                newbad.append(r)
        print("完全修好           %d 段 / %.2fs" % (
            len(improved), sum(r[1] - r[0] for r, _ in improved)))
        for r, _ in improved:
            print("   %8.2f-%8.2f  %+6.0fc" % (r[0], r[1], r[2]))
        print("部分改善           %d 段 (剩余 %.2fs)" % (
            len(partial), sum(rem for _, rem in partial)))
        for r, rem in partial:
            print("   %8.2f-%8.2f  原 %.2fs -> 剩余 %.2fs" % (r[0], r[1], r[1] - r[0], rem))
        print("新引入的坏段       %d 段 / %.2fs  <-- 关键风险" % (
            len(newbad), sum(e - s for s, e, _ in newbad)))
        for s, e, d in newbad:
            print("   %8.2f-%8.2f  %+6.0fc" % (s, e, d))
        verdict = "PASS" if not newbad and cur["bad_sec"] <= base["bad_sec"] else "REVIEW"
    else:
        verdict = "PASS" if cur["bad_sec"] == 0 else "REVIEW"

    print("\n全部坏段明细:")
    for s, e, d in cur["runs"]:
        print("   %8.2f-%8.2f  %+6.0fc  (%.2fs)" % (s, e, d, e - s))
    print("\n判定: %s" % verdict)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
