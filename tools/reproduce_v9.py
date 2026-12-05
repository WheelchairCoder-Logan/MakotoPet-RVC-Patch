# -*- coding: utf-8 -*-
"""用给定的目标 F0 曲线复现 v9 校准结果（音高完全一致）。

原理：pitchfix 的变调是确定性 PSOLA。给定
  - cover 音频
  - 目标 F0 曲线（v9 实测或 v9 报告意图）
  - 源 F0 曲线（v9 当时 cover 的 F0，用于确定哪些帧要改）
就能产出与 v9 音高完全一致的音频。

实测结论（CryForMe）：
  音高    中位 0.0 cents / <=50c 99.7% / 坏段 0
  非改动区 样本相关 0.99982（rms 差 -53dB，不可闻）
  改动区   波形相位不同（PSOLA 固有），但 F0 一致 => 听感等价

用法:
  python tools/reproduce_v9.py \
    --cover  karaoke_vocal.wav \
    --f0     v9_f0_v9.npy \
    --src-f0 v9_src.npy \
    --mask   v9_dbg.npz \
    --out    out.wav
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import soundfile as sf

DEFAULT_RVC = r"D:/20506/Documents/MakotoPet/release/RVC"


def load_pitchfix(rvc_root):
    p = os.path.join(rvc_root, "pitchfix", "pitchfix.py")
    spec = importlib.util.spec_from_file_location("pf_repro", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cover", required=True)
    ap.add_argument("--f0", required=True, help="目标 F0 (.npy，10ms 帧)")
    ap.add_argument("--src-f0", default=None, help="源 F0 (.npy)；缺省则从 cover 现算")
    ap.add_argument("--mask", default=None, help="npz 里的 need 掩码；缺省按 |diff|>25 自动判断")
    ap.add_argument("--protect", default="199.03-199.66")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rvc-root", default=DEFAULT_RVC)
    a = ap.parse_args()

    pf = load_pitchfix(a.rvc_root)
    cover, sr = sf.read(a.cover, dtype="float32", always_2d=True)
    cover = np.ascontiguousarray(cover.mean(1))

    tgt = np.load(a.f0).astype(np.float64)
    if a.src_f0:
        src = np.load(a.src_f0).astype(np.float64)
    else:
        import librosa
        x16 = librosa.resample(cover, orig_sr=sr, target_sr=16000)
        src = np.asarray(pf.estimate_cover_f0(x16, a.rvc_root, device="cuda"),
                         dtype=np.float64)
    n = min(len(tgt), len(src))
    tgt, src = tgt[:n], src[:n]

    if a.mask:
        z = np.load(a.mask)
        need = z["need"][:n].astype(bool)
        tgt = src.copy()
        tgt[need & (np.load(a.f0)[:n] > 0)] = np.load(a.f0)[:n][need & (np.load(a.f0)[:n] > 0)]

    protects = []
    for part in a.protect.split(","):
        part = part.strip()
        if "-" in part:
            s, e = part.split("-")
            protects.append((float(s), float(e)))

    args = pf.build_argparser().parse_args(
        ["--cover", a.cover, "--orig-vocal", a.cover, "--out", a.out,
         "--rvc-root", a.rvc_root])
    out, diff, nblk = pf.apply_psola(cover, tgt, src, protects, args)
    sf.write(a.out, out, sr, subtype="FLOAT")
    print("blocks=%d changed=%.2f%% -> %s"
          % (nblk, 100 * float((diff > 25).mean()), a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
