# -*- coding: utf-8 -*-
"""3:30-4:00 区间复盘：多源 F0 + 抖动 + 分离泄漏 + 补洞覆盖。

输出每 0.5s 一行：v9 / 原唱分离(bsr368) / RVC 翻唱 / 成品，以及帧间抖动与偏差。
另给：
  - 分离泄漏：bsr368 人声轨与伴奏轨在该区的相关系数、低频能量占比
  - 补洞覆盖：按 orig_patch 的判据算出该区被替换的段与总时长
"""
import importlib.util
import os
import sys

import numpy as np
import soundfile as sf
import librosa

RVC = r"D:/20506/Documents/MakotoPet/release/RVC"
V9 = r"D:/20506/Documents/MakotoPet/产物区/一键校准_全曲人声_v9.wav"
BS_V = r"D:/20506/Documents/MakotoPet/产物区/_sepref/bsr368_vocal/cfm1a2b3c4d5e6f_input_vocals.wav"
BR = r"C:/Users/20506/Desktop/模型训练/RVC本地/bridge_out"
KARA = os.path.join(BR, "e053b23e72c84ef58d64bd6a6757f4ef_vocal.wav")
INS = os.path.join(BR, "e053b23e72c84ef58d64bd6a6757f4ef_ins.wav")
RVCV = os.path.join(BR, "ae087796b58b45e08ef5147a84d732ac_final.wav")
FINAL = r"D:/20506/Documents/MakotoPet/产物区/音符级对齐验收/_real_v27_padprotect.wav"
SONG = r"C:/Users/20506/Desktop/模型训练/翻唱素材/Cry For Me (feat. Ami)-Michita.mp3"

T0, T1 = 208.0, 242.0


def load_pf():
    p = os.path.join(RVC, "pitchfix", "pitchfix.py")
    spec = importlib.util.spec_from_file_location("pf_rev", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def f0_of(path, pf):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    return np.asarray(pf.estimate_cover_f0(x, RVC, device="cuda"), dtype=float)


def cents(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1200 * np.log2(np.asarray(a) / np.asarray(b))


def jitter(f, a, b):
    """帧间抖动（cents）：相邻有效帧音高的平均绝对变化。"""
    seg = f[int(a * 100):int(b * 100)]
    seg = seg[seg > 0]
    if len(seg) < 4:
        return 0.0
    d = np.abs(cents(seg[1:], seg[:-1]))
    d = d[d < 600]
    return float(np.median(d)) if len(d) else 0.0


def main():
    pf = load_pf()
    print("[1] 计算各路 F0 ...", flush=True)
    F = {}
    for name, p in (("v9", V9), ("bs", BS_V), ("kara", KARA), ("rvc", RVCV), ("out", FINAL)):
        F[name] = f0_of(p, pf)
        print("    %-5s %d 帧" % (name, len(F[name])), flush=True)

    print("\n===== 210-242s F0 对照（每 0.5s 取中位；括号内为相对 v9 的 cents）=====")
    print("  t      v9    bs  kara   rvc   out | out-v9  jit(v9) jit(out)")
    for t in np.arange(T0, T1, 0.5):
        a, b = int(t * 100), int((t + 0.5) * 100)

        def med(k):
            s = F[k][a:b]
            s = s[s > 0]
            return float(np.median(s)) if len(s) else 0.0

        v9, bs, ka, rv, ou = med("v9"), med("bs"), med("kara"), med("rvc"), med("out")
        dev = cents(ou, v9) if (ou > 0 and v9 > 0) else 0.0
        print("%6.1f %5.0f %5.0f %5.0f %5.0f %5.0f | %+6.0f %7.0f %8.0f"
              % (t, v9, bs, ka, rv, ou, dev,
                 jitter(F["v9"], t, t + 0.5), jitter(F["out"], t, t + 0.5)))

    # ---- 分离泄漏 ----
    print("\n===== 分离泄漏（bsr368 人声轨 vs 伴奏轨，210-242s）=====")
    for name, p in (("bs_vocal", BS_V), ("kara_vocal", KARA)):
        xv, sr = sf.read(p, dtype="float32", always_2d=True)
        xv = xv.mean(1)
        xi, _ = sf.read(INS, dtype="float32", always_2d=True)
        xi = xi.mean(1)
        n = min(len(xv), len(xi))
        a, b = int(T0 * sr), int(min(T1 * sr, n))
        v, i = xv[a:b], xi[a:b]
        c = float(np.corrcoef(v, i)[0, 1]) if len(v) > 10 else 0.0
        # 低频占比：伴奏基频多在 100-250Hz
        V = np.abs(np.fft.rfft(v * np.hanning(len(v))))
        Fq = np.fft.rfftfreq(len(v), 1.0 / sr)
        band = lambda lo, hi: float(V[(Fq >= lo) & (Fq < hi)].sum())
        tot = band(20, 8000) + 1e-9
        print("%-10s corr(vocal,ins)=%+.3f  <250Hz=%.1f%%  250-1k=%.1f%%  1k-4k=%.1f%%"
              % (name, c, 100 * band(20, 250) / tot, 100 * band(250, 1000) / tot,
                 100 * band(1000, 4000) / tot))

    # ---- 补洞覆盖 ----
    print("\n===== 原曲补洞覆盖（本区间，判据 F0==0 且 能量<=0.45*原唱）=====")
    cov, sr = sf.read(FINAL, dtype="float32", always_2d=True)
    cov = cov.mean(1)
    org, _ = sf.read(BS_V, dtype="float32", always_2d=True)
    org = org.mean(1)
    if sr != 16000:
        cov16 = librosa.resample(cov, orig_sr=sr, target_sr=16000)
    else:
        cov16 = cov
    n = min(len(F["out"]), len(org) // 1)
    hop = 160
    a0, b0 = int(T0 * 100), int(T1 * 100)
    segs, cur = [], None
    for k in range(a0, min(b0, n)):
        t = k * 0.01
        s16 = int(t * 16000)
        e16 = s16 + hop
        rc = float(np.sqrt(np.mean(cov16[s16:e16] ** 2))) if e16 <= len(cov16) else 0.0
        ro = float(np.sqrt(np.mean(org[s16:e16] ** 2))) if e16 <= len(org) else 0.0
        miss = (F["out"][k] <= 0) and (rc <= 0.45 * ro)
        if miss and cur is None:
            cur = [t, t]
        elif miss:
            cur[1] = t
        elif cur is not None:
            segs.append(tuple(cur))
            cur = None
    if cur:
        segs.append(tuple(cur))
    tot = sum(e - s for s, e in segs)
    print("补洞段 %d 个，合计 %.2fs / 区间 34s" % (len(segs), tot))
    for s, e in segs:
        if e - s >= 0.1:
            print("   %.2f-%.2f (%.2fs)" % (s, e, e - s))


if __name__ == "__main__":
    main()
