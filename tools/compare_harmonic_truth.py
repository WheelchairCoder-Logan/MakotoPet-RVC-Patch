# -*- coding: utf-8 -*-
"""基于音频谐波真值的验收（不依赖 RMVPE）。

compare_vs_v9 用 RMVPE 读参考音频，而 RMVPE 在 4:3 盲区把真值读成 3/4，
连 v9 黄金音频也会被读错（3:34 处 471 读成 359）。因此当成品把 4:3 修对时，
compare_vs_v9 反而报"新坏段"——这是假阴性。

本脚本直接从音频波形用长窗谐波列求每个音符的真值，对候选与参考逐音符比对，
给出与 compare_vs_v9 同格式的判定（新引入坏段 / 修好 / 剩余）。

用法:
  runtime/python.exe tools/compare_harmonic_truth.py \
      --candidate 成品干声.wav --baseline 改动前干声.wav \
      --notes GAME音符.json [--ref v9.wav]
"""
import argparse
import json
import numpy as np
import soundfile as sf

NFFT = 65536


def harmonic_truth(x16, sr16, t0, t1, lo=200.0, hi=620.0, step=2.0, max_win=0.6):
    a, b = int(t0 * sr16), int(t1 * sr16)
    if b - a < 256:
        return 0.0
    if (t1 - t0) > max_win:
        nseg = int(np.ceil((t1 - t0) / max_win))
        edges = np.linspace(t0, t1, nseg + 1)
        vals = [harmonic_truth(x16, sr16, edges[k], edges[k + 1], lo, hi, step, max_win)
                for k in range(nseg)]
        vals = [v for v in vals if v > 0]
        return float(np.median(vals)) if vals else 0.0
    seg = x16[a:b]
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), NFFT))
    F = np.fft.rfftfreq(NFFT, 1.0 / sr16)
    best, bs = 0.0, -1.0
    for f in np.arange(lo, hi, step):
        sc = 0.0
        for k, w in enumerate([1.0, 0.9, 0.7, 0.5, 0.35, 0.25], 1):
            m = (F >= f * k * 0.99) & (F <= f * k * 1.01)
            if m.any():
                sc += w * float(S[m].max())
        if sc > bs:
            bs, best = sc, float(f)
    return best


def load16(path, sr_t=16000):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != sr_t:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=sr_t)
    return np.asarray(x, dtype=np.float64), sr_t


def cents(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1200.0 * np.log2(max(a, 1e-6) / max(b, 1e-6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--notes", required=True)
    ap.add_argument("--ref", default="")
    a = ap.parse_args()

    notes = json.load(open(a.notes, encoding="utf8"))
    cand, sr = load16(a.candidate)
    base, _ = load16(a.baseline)
    ref = load16(a.ref)[0] if a.ref else None

    rows = []
    for o in notes:
        t0, t1 = float(o["t0"]), float(o["t1"])
        if t1 - t0 < 0.05:
            continue
        refv = harmonic_truth(ref, sr, t0, t1) if ref is not None else 0.0
        gold = refv if refv > 0 else harmonic_truth(base, sr, t0, t1)
        cv = harmonic_truth(cand, sr, t0, t1)
        bv = harmonic_truth(base, sr, t0, t1)
        if gold <= 0 or cv <= 0 or bv <= 0:
            continue
        rows.append({"t0": t0, "t1": t1, "gold": gold,
                     "cand": cv, "base": bv,
                     "dev_c": cents(cv, gold), "dev_b": cents(bv, gold)})

    THR = 200.0
    fixed, newbad, remain = [], [], []
    for r in rows:
        was_bad = abs(r["dev_b"]) > THR
        is_bad = abs(r["dev_c"]) > THR
        if was_bad and not is_bad:
            fixed.append(r)
        elif not was_bad and is_bad:
            newbad.append(r)
        elif is_bad:
            remain.append(r)
    dur = lambda xs: sum(r["t1"] - r["t0"] for r in xs)
    print("音符数 %d" % len(rows))
    print("完全修好 %d 段 / %.2fs" % (len(fixed), dur(fixed)))
    for r in fixed:
        print("   %.2f-%.2f %+.0fc -> %+.0fc" % (r["t0"], r["t1"], r["dev_b"], r["dev_c"]))
    print("新引入坏段 %d 段 / %.2fs" % (len(newbad), dur(newbad)))
    for r in newbad:
        print("   %.2f-%.2f %+.0fc -> %+.0fc (gold %.0f)" % (
            r["t0"], r["t1"], r["dev_b"], r["dev_c"], r["gold"]))
    print("剩余坏段 %d 段 / %.2fs" % (len(remain), dur(remain)))
    for r in remain:
        print("   %.2f-%.2f %+.0fc" % (r["t0"], r["t1"], r["dev_c"]))
    verdict = "PASS" if not newbad and len(fixed) >= len(remain) else "REVIEW"
    print("判定: %s" % verdict)


if __name__ == "__main__":
    main()
