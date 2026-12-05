# -*- coding: utf-8 -*-
"""原唱补洞 worker（独立进程，自带 RMVPE，避免与 bridge 主进程抢显存）。

在成品域处理：
  1) 按 lstsq 系数把「翻唱人声 + 伴奏」混成成品；
  2) 塌陷段用未分离原曲替换（原唱+原伴奏）；
  3) 等功率 cos/sin 交叉淡化消除接缝。
输出即最终成品（含伴奏），bridge 作为 resultFile 返回，伴奏字段置空。

用法:
  runtime/python.exe -I orig_patch_worker.py \
      --cover=<翻唱人声wav> --raw=<原曲wav> --ins=<伴奏wav> \
      --orig=<bs分离人声wav> --out=<成品wav> \
      [--ratio=0.45] [--json=<状态json>]

判据：翻唱 F0==0 且 翻唱能量 <= ratio * bs原唱能量；F0>0 的帧不处理。
淡化：等功率 cos/sin 振幅权重 + 自适应窗口（目标 35ms，两端≤段长 45%）。
"""
import os, sys, json, argparse, types

# 以脚本所在目录为根（不依赖调用方的 cwd），保证 assets/ 等相对路径可解析
now_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(now_dir)
os.environ.setdefault("rmvpe_root", "assets/rmvpe")
sys.path.insert(0, now_dir)
sys.modules.setdefault("webui", types.ModuleType("webui"))

import numpy as np
import soundfile as sf
import librosa
from infer.rmvpe import RMVPE

SR = 16000
HOP = 160
RATIO = 0.45
MIN_LEN = 2
_m = None


def rmvpe():
    global _m
    if _m is None:
        _m = RMVPE('assets/rmvpe/rmvpe.pt', is_half=False, device='cuda')
    return _m


def rd(p, sr=None):
    x, s = sf.read(p, dtype='float64', always_2d=True)
    x = x.mean(1)
    if sr and s != sr:
        x = librosa.resample(x, orig_sr=s, target_sr=sr)
    return x, s


def f0_of(x):
    return np.asarray(rmvpe().infer_from_audio(np.asarray(x, dtype=np.float32), thred=0.03))


def rms16(x):
    return librosa.feature.rms(y=x, frame_length=1024, hop_length=HOP).squeeze()


def find_segments(fc, rc, ro, ratio=RATIO, min_len=MIN_LEN):
    """翻唱 F0=0 且能量相对原唱塌陷才补；F0>0 的帧不处理。"""
    mask = (fc <= 0) & (rc <= ratio * ro)
    L = len(mask); segs = []; i = 0
    while i < L:
        if not mask[i]:
            i += 1; continue
        j = i
        while j < L and mask[j]:
            j += 1
        segs.append([i, j]); i = j
    return [(s, e) for s, e in segs if e - s >= min_len]


def mix_base(cover, ins, orig_bs, raw, sr):
    """lstsq([bs人声, 伴奏] -> 原曲) 求混音系数，再作用于翻唱人声。

    拟合必须用「有人声」的帧：若前奏/间奏人声静音（bs人声≈0），
    在这些帧上拟合会把人声系数压到 0，导致整首成品变成纯伴奏。
    用 bs人声能量掩码排除静音帧；再对异常小的系数加保护回退。
    """
    n = min(len(cover), len(ins), len(orig_bs), len(raw))
    A = np.column_stack([orig_bs[:n], ins[:n]])
    raw_n = raw[:n]
    # 人声能量掩码：只保留 bs人声有信号的帧
    rms = np.sqrt(np.mean(A ** 2, axis=1))
    nz = rms[rms > 0]
    if nz.size > 100:
        thr = max(0.005, float(np.percentile(nz, 70)) * 0.3)
        mask = rms > thr
    else:
        mask = np.ones(n, dtype=bool)
    if int(mask.sum()) > 1000:
        coef = np.linalg.lstsq(A[mask], raw_n[mask], rcond=None)[0]
    else:
        coef = np.linalg.lstsq(A, raw_n, rcond=None)[0]
    # 保护：人声系数异常小说明拟合不可靠，回退到经验值
    if not np.isfinite(coef[0]) or coef[0] < 0.3:
        coef = np.array([0.9744, 0.995], dtype=np.float64)
    cn = min(len(cover), len(ins))
    return coef[0] * cover[:cn] + coef[1] * ins[:cn], coef


def patch_with_raw(base, raw, segs, sr, fade_ms=35):
    """成品域：塌陷段用原曲替换，等功率 cos/sin 交叉淡化。"""
    n = min(len(base), len(raw)); base, raw = base[:n], raw[:n]
    y = base.copy()
    for s, e in segs:
        a = int(s * HOP * sr / SR); b = int(e * HOP * sr / SR)
        a = max(0, a); b = min(n, b)
        if b <= a:
            continue
        seglen = b - a
        fade = min(int(fade_ms * sr / 1000.0), int(0.45 * seglen))
        fade = max(1, fade)
        wc = np.ones(seglen); wo = np.zeros(seglen)
        if 2 * fade < seglen:
            t = np.linspace(0, np.pi / 2, fade)
            wc[:fade] = np.cos(t); wo[:fade] = np.sin(t)
            wc[seglen - fade:] = np.cos(t)[::-1]; wo[seglen - fade:] = np.sin(t)[::-1]
        else:
            half = seglen // 2
            t1 = np.linspace(0, np.pi / 2, max(1, half))
            t2 = np.linspace(0, np.pi / 2, max(1, seglen - half))
            wc[:len(t1)] = np.cos(t1); wo[:len(t1)] = np.sin(t1)
            wc[len(t1):] = np.cos(t2)[::-1]; wo[len(t1):] = np.sin(t2)[::-1]
        y[a:b] = base[a:b] * wc + raw[a:b] * wo
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cover", required=True)   # 翻唱人声
    ap.add_argument("--raw", required=True)     # 未分离原曲（补洞源）
    ap.add_argument("--ins", required=True)     # karaoke 伴奏
    ap.add_argument("--orig", required=True)    # bs 分离人声（判据参照）
    ap.add_argument("--out", required=True)     # 成品（含伴奏）
    ap.add_argument("--ratio", type=float, default=RATIO)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    result = {"ok": False, "nseg": 0, "sec": 0.0, "wrong": 0, "error": None}
    try:
        cover, sr = rd(a.cover)
        raw, _ = rd(a.raw, sr)
        ins, _ = rd(a.ins, sr)
        orig_bs, _ = rd(a.orig, sr)

        cov16, _ = rd(a.cover, SR)
        orig16, _ = rd(a.orig, SR)
        L = min(len(cov16), len(orig16))
        cov16, orig16 = cov16[:L], orig16[:L]
        fc = f0_of(cov16); rc = rms16(cov16); ro = rms16(orig16)
        L2 = min(len(fc), len(rc), len(ro))
        segs = find_segments(fc[:L2], rc[:L2], ro[:L2], ratio=a.ratio)
        wrong = sum(1 for s, e in segs if np.any(fc[s:e] > 0))
        sec = sum((e - s) * HOP / SR for s, e in segs)

        base, coef = mix_base(cover, ins, orig_bs, raw, sr)
        y = patch_with_raw(base, raw, segs, sr)
        pk = float(np.max(np.abs(y)))
        if pk > .98:
            y = y / pk * .98
        sf.write(a.out, y.astype(np.float32), sr, subtype='PCM_16')
        result = {"ok": True, "nseg": len(segs), "sec": round(sec, 3),
                  "wrong": wrong, "sr": sr, "coef": [round(float(c), 4) for c in coef]}
    except Exception as e:
        import traceback
        traceback.print_exc()
        result["error"] = str(e)
    msg = json.dumps(result, ensure_ascii=False)
    print(msg)
    if a.json:
        with open(a.json, 'w', encoding='utf-8') as f:
            f.write(msg)


if __name__ == '__main__':
    main()
