# -*- coding: utf-8 -*-
"""不受 4:3 亚谐波盲区影响的音高估计器。

RMVPE 在这类音色上会把真实基频读成它的 3/4（实测：v9 音频里 471Hz 的谐波
支撑是 359Hz 的 7 倍，RMVPE 仍读 359）。本模块只用 RMVPE **生成候选**，
最终由 1/2/3 次谐波支撑决定选哪一个候选：

    candidates = {f, 3f/4, 4f/3, 2f/3, 3f/2, f/2, 2f}  每个 ±3% 精修

因此它能区分两种情况：
  - 音频本身对、RMVPE 读错（v9 3:34）→ 输出真值 471
  - 音频本身错（RVC 输出 3:34）→ 仍输出 359，不假装修好

用法:
    f = estimate(x16, rmvpe_f0)     # x16: 16k 单声道 float
"""
import numpy as np

HOP = 160          # 10ms
SR = 16000
WIN = 0.6
NFFT = 16384


def _candidates(f):
    if f <= 0:
        return []
    # 不放 f/2 与 2f：倍频候选在强二倍谐波处会把 359 读成 718（八度错误），
    # 而 4:3 盲区的所有误读都落在 3/4 附近，这两个候选就够了。
    return [f, f * 0.75, f * 4.0 / 3.0, f * 2.0 / 3.0, f * 1.5]


def estimate(x16, rmvpe_f0, win=WIN, margin=1.25, verbose=False):
    """返回与 rmvpe_f0 等长的谐波 F0（10ms 帧）。"""
    x16 = np.asarray(x16, dtype=np.float64)
    nfr = min(len(rmvpe_f0), max(0, int(len(x16) / HOP)))
    out = np.zeros(nfr, dtype=np.float64)
    half = int(win * SR / 2)
    win_fn = np.hanning(half * 2)
    # 候选频点：每个基准 ±3%，步长 0.5%
    mults = np.arange(0.97, 1.031, 0.005)
    base_k = np.array([1, 2, 3], dtype=float)
    weights = np.array([1.0, 0.8, 0.5])

    for i in range(nfr):
        f = float(rmvpe_f0[i])
        if f <= 0:
            continue
        c = int((i + 0.5) * HOP)
        a, b = max(0, c - half), min(len(x16), c + half)
        if b - a < 512:
            out[i] = f
            continue
        seg = x16[a:b]
        S = np.abs(np.fft.rfft(seg * win_fn[:len(seg)], NFFT))
        Fq = np.fft.rfftfreq(NFFT, 1.0 / SR)

        best, best_s, best_h1 = f, -1.0, 0.0
        for base in _candidates(f):
            if base < 60 or base > 1200:
                continue
            hz = base * mults
            fr = (hz[:, None] * base_k[None, :]).ravel()
            lo = np.searchsorted(Fq, fr * 0.985, side="left")
            hi = np.searchsorted(Fq, fr * 1.015, side="right")
            hi = np.maximum(hi, lo + 1)
            # 逐 bin 取窗内最大值（fft 已算好，O(候选数)）
            vals = np.array([S[l:h].max() if l < len(S) else 0.0
                             for l, h in zip(lo, hi)]).reshape(-1, 3)
            sc = vals @ weights
            k = int(np.argmax(sc))
            if sc[k] > best_s:
                best_s = float(sc[k])
                best = float(hz[k // 3])
                best_h1 = float(vals[k // 3, 0])

        # 只有新候选明显胜出才改，避免噪声把在调的音改掉
        # RMVPE 读数可能本身偏 2~3%（368 vs 真值 359），当前基频用 ±3% 找峰
        cur_lo = np.searchsorted(Fq, f * 0.97)
        cur_hi = max(cur_lo + 1, np.searchsorted(Fq, f * 1.03))
        cur_s, cur_h1 = 0.0, 0.0
        for k, w in zip(base_k, weights):
            l = np.searchsorted(Fq, f * k * 0.985)
            h = max(l + 1, np.searchsorted(Fq, f * k * 1.015))
            if l < len(S):
                v = float(S[l:h].max())
                cur_s += w * v
                if k == 1:
                    cur_h1 = v
        # 一次谐波硬约束：谐波总和容易被候选的二倍频骗到（RVC 翻唱 359Hz
        # 的二倍频恰好是 471Hz 的基频），但真正基频处一定有自己的一次谐波。
        ok_h1 = best_h1 >= 0.7 * max(cur_h1, 1e-9)
        out[i] = best if (ok_h1 and best_s >= margin * max(cur_s, 1e-9)) else f

    if verbose:
        print("[harmonic_f0] %d frames, voiced %d" % (nfr, int((out > 0).sum())))
    return out
