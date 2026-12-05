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


def f0_of(x, chunk_sec=30.0):
    """RMVPE F0，长音频分块推理。

    RMVPE 对超长输入会静默截断（317s 单次只返回 199 帧），导致补洞
    判据只覆盖开头几秒、后面的假人声段全部漏掉。按 30s 分块并拼接，
    保证输出帧数与 10ms 网格对齐；块间不重叠，边界 1~2 帧的微小误差
    不影响补洞段级判定。
    """
    x = np.asarray(x, dtype=np.float32)
    if chunk_sec <= 0 or len(x) <= int(SR * chunk_sec):
        return np.asarray(rmvpe().infer_from_audio(x, thred=0.03))
    blk = int(SR * chunk_sec)
    parts = []
    for st in range(0, len(x), blk):
        parts.append(np.asarray(rmvpe().infer_from_audio(
            x[st:st + blk], thred=0.03)))
    return np.concatenate(parts) if parts else np.zeros(0)


def rms16(x):
    return librosa.feature.rms(y=x, frame_length=1024, hop_length=HOP).squeeze()


def _stable_raw_f0(fr, win=30):
    """原曲 F0 的稳定参照：局部中位 + 稳定性门控。

    只在原曲基频连续稳定时才给出参照值，避免原曲自身八度误读
    （如 BadApple 的 77Hz 误判）造成假阳性补洞。
    """
    n = len(fr)
    ref = np.zeros(n)
    ok = np.zeros(n, dtype=bool)
    for i in range(n):
        u = fr[max(0, i - win):min(n, i + win + 1)]
        u = u[u > 0]
        if len(u) >= 10:
            ref[i] = np.median(u)
            ok[i] = np.median(np.abs(1200 * np.log2(u / ref[i]))) < 40
    return ref, ok


def find_segments(fc, rc, ro, fr=None, ratio=RATIO, min_len=MIN_LEN):
    """原曲补洞窗口。翻唱塌陷段用未分离原曲替换。

    常规路径（分离正常）：翻唱 F0=0 且能量相对原唱塌陷才补。
    回退路径（分离失败，ro 有效帧 < 5%）：bs 分离人声几乎全静音时，
    ro 无法作能量参照，假人声段（RVC 从伴奏残留合成的跳变音）会漏补。
    此时改用原曲 F0 作参照：原曲基频稳定、翻唱相对原曲偏高 400~1500
    cents 且翻唱有声的帧判为假人声，纳入补洞。BadApple 等分离正常的
    歌曲 qual 远高于阈值，走常规路径，行为与旧版逐位一致。
    """
    n = min(len(fc), len(rc), len(ro))
    fc, rc, ro = fc[:n], rc[:n], ro[:n]
    base = (fc <= 0) & (rc <= ratio * ro)
    qual = float(np.mean(ro > 0.01))
    mask = base
    mode = 'normal'
    if qual < 0.05:
        if fr is None:
            print('[patch] WARN: sep quality %.3f (<0.05) but no raw F0; '
                  'fallback disabled' % qual, flush=True)
        else:
            fr = fr[:n]
            ref, ok = _stable_raw_f0(fr)
            dev = np.zeros(n)
            m = (fc > 0) & (ref > 0) & ok
            dev[m] = 1200 * np.log2(fc[m] / ref[m])
            fake = (dev >= 400) & (dev <= 1500) & (rc > 0.01)
            mask = base | fake
            mode = 'fallback'
            print('[patch] sep quality %.3f (<0.05): fallback to raw-F0 '
                  'reference, %d fake-vocal frames' % (qual, int(fake.sum())),
                  flush=True)
    segs = []; i = 0
    while i < n:
        if not mask[i]:
            i += 1; continue
        j = i
        while j < n and mask[j]:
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
        raw16, _ = rd(a.raw, SR)
        fr = f0_of(raw16[:len(fc) * HOP])   # 帧数 -> 16k 样本数（10ms/帧）
        L2 = min(len(fc), len(rc), len(ro), len(fr))
        segs = find_segments(fc[:L2], rc[:L2], ro[:L2], fr[:L2], ratio=a.ratio)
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
