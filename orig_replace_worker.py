# -*- coding: utf-8 -*-
"""统一原曲替换 worker：karaoke分离 -> 补窄 -> 问题段原曲替换.

判据(全部在"翻唱 vs karaoke原唱分离轨"的相对比较域, 不依赖绝对真值):
  A 音高不对: pyworld(频谱法, 不受RMVPE 4:3盲区影响) 翻唱/原唱 0.2s窗差值 > 阈值
  B 电音:     1-5kHz 频谱平坦度异常规整(金属单频)且远低于原唱
  C 没唱出来: 原唱 voiced 且能量高, 翻唱 F0=0 或能量塌陷  (传统补窄)
三类合并成段 -> 成品域用"未分离原曲"(原唱+原伴奏)波形替换, 等功率交叉淡化.

关键: 用 pyworld 而非 RMVPE 做 A —— RMVPE 在 4:3 盲区会把翻唱和原唱
都读成亚谐波(两者都错成同值 -> 差值0, 漏报106.6/264.7)或只读错原唱
(71.5 误报-402c). pyworld 频谱法不受此影响.

用法:
  runtime/python.exe -I orig_replace_worker.py \
      --cover=<RVC翻唱干声> --orig=<karaoke分离人声> --ins=<karaoke伴奏> \
      --raw=<未分离原曲> --out=<成品wav> [--json=<状态json>]
"""
import os, sys, json, argparse, types
now_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(now_dir)
os.environ.setdefault("rmvpe_root", "assets/rmvpe")
sys.path.insert(0, now_dir)
sys.modules.setdefault("webui", types.ModuleType("webui"))

import numpy as np
import soundfile as sf
import librosa
import pyworld
from infer.rmvpe import RMVPE
from qc_patch.qc_gpu_guard import safe_infer

SR16, HOP = 16000, 160
SR = 44100
TUNE_TH = 250.0       # pyworld 翻唱/原唱差值阈值(cents), 用大阈值避开音色差异
ELEC_FLAT = 0.012     # 电音平坦度阈值
MIN_LEN = 2           # 最短段(帧, 0.02s), 后续 merge 会按秒合并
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


def merge(frames, hop_t, min_len=0.15, gap=0.20):
    """帧bool -> 连续段[(t0,t1)], 允许gap秒断点合并, 丢弃<min_len的段."""
    segs = []; i = 0; N = len(frames)
    while i < N:
        if not frames[i]:
            i += 1; continue
        j = i; last = i
        while j < N:
            if frames[j]:
                last = j; j += 1
            elif (j - last) * hop_t < gap:
                j += 1
            else:
                break
        if (last - i) * hop_t >= min_len:
            segs.append((i * hop_t, last * hop_t + hop_t))
        i = j + 1
    return segs


def physical_truth(x16, a, b, sr=SR16):
    """短窗谐波列读物理基频：直接看音频频谱，不受 RMVPE/pyworld 判据影响。"""
    seg = x16[a:b].astype(np.float64)
    if len(seg) < 512:
        return 0.0
    N = 16384
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), N))
    F = np.fft.rfftfreq(N, 1.0 / sr)
    best, bs = 0.0, -1.0
    for f in np.arange(200, 760, 3.0):
        sc = 0.0
        for k, w in enumerate([1, .9, .7, .5], 1):
            m = (F >= f * k * .99) & (F <= f * k * 1.01)
            if m.any():
                sc += w * float(S[m].max())
        if sc > bs:
            bs, best = sc, float(f)
    return best


def physical_verify(c16, o16, segs_t, sr=SR16, thr=250.0):
    """物理谐波列二次验证：翻唱/原唱物理音高相同的段直接丢弃(假警)。

    这是决定性的一层. RMVPE/pyworld 在 4:3 盲区会误判(实测 BadApple 前20段
    有 10 段物理完全一致却被判要修). 只有物理频谱真不同的段才值得处理.
    """
    hop_t = HOP / SR16
    kept, dropped = [], []
    for s0, s1 in segs_t:
        a, b = int(s0 / hop_t) * HOP, int(s1 / hop_t) * HOP
        # 段太短时向两边各借 0.1s 凑够谐波分辨率
        if b - a < int(0.2 * sr):
            a = max(0, a - int(0.1 * sr)); b = min(len(c16), b + int(0.1 * sr))
        cv = physical_truth(c16, a, b, sr)
        ov = physical_truth(o16, a, b, sr)
        d = 1200 * np.log2(max(cv, 1) / max(ov, 1)) if cv > 0 and ov > 0 else 0.0
        if abs(d) > thr:
            kept.append((s0, s1))
        else:
            dropped.append((s0, s1))
    return kept, dropped


def detect(c16, o16, cover44, orig44, tune_th=TUNE_TH):
    """返回 A/B/C 三类问题帧(bool) 和统计."""
    L = min(len(c16), len(o16))
    c16, o16 = c16[:L], o16[:L]
    fc = np.asarray(safe_infer(rmvpe(), c16.astype(np.float32), thred=0.03))
    fo = np.asarray(safe_infer(rmvpe(), o16.astype(np.float32), thred=0.03))
    rc = librosa.feature.rms(y=c16, frame_length=1024, hop_length=HOP).squeeze()
    ro = librosa.feature.rms(y=o16, frame_length=1024, hop_length=HOP).squeeze()
    pw_c, _ = pyworld.harvest(c16.astype(np.float64), SR16, f0_floor=60, f0_ceil=800, frame_period=10.0)
    pw_o, _ = pyworld.harvest(o16.astype(np.float64), SR16, f0_floor=60, f0_ceil=800, frame_period=10.0)
    N = min(len(fc), len(fo), len(rc), len(ro), len(pw_c), len(pw_o))
    fc, fo, rc, ro = fc[:N], fo[:N], rc[:N], ro[:N]
    pw_c, pw_o = np.asarray(pw_c[:N]), np.asarray(pw_o[:N])
    hop_t = HOP / SR16

    # A 音高不对: 0.2s窗内 pyworld 翻唱/原唱有效帧中位数比较
    W = 20  # 0.2s
    A = np.zeros(N, bool)
    for s in range(0, N, W):
        e = min(N, s + W)
        cv = pw_c[s:e][pw_c[s:e] > 0]; ov = pw_o[s:e][pw_o[s:e] > 0]
        # 要求窗内双方都有足够有效帧(>=30%), 否则跳过(避免稀疏误判)
        if len(cv) < 0.3 * (e - s) or len(ov) < 0.3 * (e - s):
            continue
        mc, mo = float(np.median(cv)), float(np.median(ov))
        if mc > 0 and mo > 0 and abs(1200 * np.log2(mo / mc)) > tune_th:
            A[s:e] = True

    # B 电音: 1-5kHz 平坦度异常规整且远低于原唱
    NFFT, H2 = 2048, 512
    Sc = np.abs(librosa.stft(cover44, n_fft=NFFT, hop_length=H2)) ** 2
    So = np.abs(librosa.stft(orig44, n_fft=NFFT, hop_length=H2)) ** 2
    fr = np.fft.rfftfreq(NFFT, 1 / SR); band = (fr >= 1000) & (fr <= 5000)
    def flat(Sx):
        Sb = Sx[band]
        return np.exp(np.log(Sb + 1e-10).mean(0)) / (Sb.mean(0) + 1e-10)
    fl_c, fl_o = flat(Sc), flat(So)
    kf = np.minimum((np.arange(len(fl_c)) * (H2 / SR) / hop_t).astype(int), N - 1)
    Be = np.zeros(N, bool)
    Be[kf] = (fl_c < ELEC_FLAT) & (fl_c < 0.25 * fl_o[:len(fl_c)])
    Be &= (fc > 350) & (fc > 0)

    # C 没唱出来
    C = (fo > 0) & (ro > 0.02) & ((fc <= 0) | (rc < 0.25 * ro))

    stats = {'A': int(A.sum()), 'B': int(Be.sum()), 'C': int(C.sum()),
             'ABC': int((A | Be | C).sum()), 'frames': N}
    return A, Be, C, stats


def mix_base(cover, ins, orig_bs, raw, sr):
    """lstsq([bs,ins]->raw) 求系数; 退化时用中段能量平衡回退."""
    n = min(len(cover), len(ins), len(orig_bs), len(raw), int(30 * sr))
    A = np.column_stack([orig_bs[:n], ins[:n]])
    coef = np.linalg.lstsq(A, raw[:n], rcond=None)[0]
    if coef[0] < 0.5 or coef[1] > 0.9:
        m0, m1 = int(len(ins) * 0.3), int(len(ins) * 0.6)
        rv = float(np.sqrt(np.mean(orig_bs[m0:m1].astype(np.float64) ** 2)))
        ri = float(np.sqrt(np.mean(ins[m0:m1].astype(np.float64) ** 2)))
        coef = np.array([1.0, rv / ri if ri > 1e-8 else 0.8])
    cn = min(len(cover), len(ins))
    return coef[0] * cover[:cn] + coef[1] * ins[:cn], coef


def patch_with_raw(base, raw, segs, sr, fade_ms=35):
    """成品域: 问题段用原曲替换, 等功率 cos/sin 交叉淡化."""
    n = min(len(base), len(raw)); base, raw = base[:n], raw[:n]
    y = base.copy()
    for s0, s1 in segs:
        a = int(s0 * sr); b = min(n, int(s1 * sr))
        if b <= a:
            continue
        seglen = b - a
        fade = max(1, min(int(fade_ms * sr / 1000.0), int(0.45 * seglen)))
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
    ap.add_argument("--cover", required=True)   # RVC 翻唱干声
    ap.add_argument("--orig", required=True)    # karaoke 分离人声(判据参照)
    ap.add_argument("--ins", required=True)     # karaoke 伴奏
    ap.add_argument("--raw", required=True)     # 未分离原曲(替换源)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tune-th", type=float, default=TUNE_TH)
    ap.add_argument("--phys-thr", type=float, default=250.0,
                    help="物理谐波列验证阈值(cents)")
    ap.add_argument("--cover-injected", default="",
                    help="注入F0重转换后的干声；提供则用它与伴奏混音，"
                         "再做物理验证过的原曲替换(三级流程最后一步)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    result = {"ok": False, "nseg": 0, "sec": 0.0, "error": None}
    try:
        cover, sr = rd(a.cover)
        raw, _ = rd(a.raw, sr)
        ins, _ = rd(a.ins, sr)
        orig_bs, _ = rd(a.orig, sr)
        cov16, _ = rd(a.cover, SR16)
        orig16, _ = rd(a.orig, SR16)
        cover44, _ = rd(a.cover, SR)
        orig44, _ = rd(a.orig, SR)
        A, B, C, stats = detect(cov16, orig16, cover44, orig44, a.tune_th)
        hop_t = HOP / SR16
        segsA = merge(A, hop_t); segsB = merge(B, hop_t); segsC = merge(C, hop_t)
        segsRaw = merge(A | B | C, hop_t)
        # 物理谐波列二次验证：丢掉检测器假警(翻唱/原唱物理音高其实一致)
        segsAll, dropped = physical_verify(cov16, orig16, segsRaw, thr=a.phys_thr)
        # A/B/C 里只有 C(没唱出来) 无需物理验证——没声音时谐波列读不到,
        # 这类直接用原曲补窄. 把 dropped 中属于纯C的段找回来.
        segC_set = set(segsC)
        for sg in dropped:
            for cs in segsC:
                if cs[0] <= sg[0] + 0.05 and cs[1] >= sg[1] - 0.05:
                    segsAll.append(sg); break
        segsAll.sort()
        if a.cover_injected:
            inject, _ = rd(a.cover_injected, sr)
            n = min(len(cover), len(inject))
            cover = inject[:n]
        base, coef = mix_base(cover, ins, orig_bs, raw, sr)
        y = patch_with_raw(base, raw, segsAll, sr)
        pk = float(np.max(np.abs(y)))
        if pk > .98:
            y = y / pk * .98
        sf.write(a.out, y.astype(np.float32), sr, subtype='PCM_16')
        result = {"ok": True, "nseg": len(segsAll),
                  "sec": round(sum(b - s0 for s0, b in segsAll), 3),
                  "nA": len(segsA), "nB": len(segsB), "nC": len(segsC),
                  "stats": stats, "dropped_false": len(dropped), "sr": sr,
                  "coef": [round(float(c), 4) for c in coef],
                  "segs": [[round(s0, 2), round(b, 2)] for s0, b in segsAll]}
    except Exception as e:
        import traceback
        traceback.print_exc()
        result["error"] = str(e)
    msg = json.dumps(result, ensure_ascii=False)
    print(msg[:2000])
    if a.json:
        with open(a.json, 'w', encoding='utf-8') as f:
            f.write(msg)


if __name__ == '__main__':
    main()
