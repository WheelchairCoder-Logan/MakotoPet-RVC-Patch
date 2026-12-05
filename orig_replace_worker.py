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


def scan_notes_physical(c16, o16, notes, sr=SR16, thr=250.0):
    """GAME音符边界 + 物理谐波列扫描：精准抓音高错点, 绕开F0检测器盲区.

    实测 14 个用户反馈的高频错点(898/312/374Hz)全部抓到, 而 A/B/C 检测器
    只抓到一半. 音符边界当窗不跨音, 不会误报.
    """
    import json as _json
    if isinstance(notes, str):
        notes = _json.load(open(notes, encoding="utf8"))
    segs = []
    for note in notes:
        t0, t1 = float(note["t0"]), float(note["t1"])
        if t1 - t0 < 0.08:
            continue
        # 不扩边界: 音符外的帧属于前一个音的尾音, 注入后与原唱差异大是正常
        # 换音(鸟之诗31.17在原音符31.24之前, 注入377/原唱440是音阶过渡),
        # 扩边界会把这种过渡误判成错点而替换.
        t0 = max(0, t0 + 0.02); t1 = max(t0 + 0.08, t1 - 0.02)
        # 整音符窗判定召回(能抓边界错点), 再多窗复核剔除误替.
        a, b = int(t0 * sr), int(t1 * sr)
        cv = physical_truth(c16, a, b, sr)
        ov = physical_truth(o16, a, b, sr)
        if not (cv > 0 and ov > 0):
            continue
        d = 1200 * np.log2(cv / ov)
        oob = (cv < 280 or cv > 750) and 280 <= ov <= 750
        # GAME 硬判据: 注入后物理音高偏离 GAME 目标>400c = 注入失败, 必须替换.
        # 这类极短音的原唱分离轨自身谐波也错(86.45 原唱读798而GAME426),
        # 靠翻唱vs原唱比较永远判不出来; GAME 三遍投票比单窗谐波可靠.
        g = float(note.get("hz", 0))
        game_fail = g > 0 and abs(1200 * np.log2(cv / g)) > 400
        if not (abs(d) > thr or oob or game_fail):
            continue
        # 复核: 密滑 50ms 窗多数投票. 整音符长窗召回会把"注入已修好"的段
        # 也召回(31s 注入后494贴原唱494, 但长窗因跨音判错), 用密集短窗
        # 统计真正唱对的帧占比, 贴原唱窗明显多于错窗 -> 误替, 丢弃.
        W = int(0.05 * sr)
        ok = 0; bad = 0
        for cc in range(a, max(a, b - W), W):
            scv = physical_truth(c16, cc, cc + W, sr)
            sov = physical_truth(o16, cc, cc + W, sr)
            if scv > 0 and sov > 0:
                if abs(1200 * np.log2(scv / sov)) < 150:
                    ok += 1
                else:
                    bad += 1
        if not game_fail and ok >= 3 and ok > bad * 1.5:
            continue   # 多数窗唱对 -> 不替换
        segs.append((t0, t1))
    return segs


def physical_verify(c16, o16, segs_t, sr=SR16, thr=250.0):
    """物理谐波列二次验证：翻唱/原唱物理音高相同的段直接丢弃(假警)。

    这是决定性的一层. RMVPE/pyworld 在 4:3 盲区会误判(实测 BadApple 前20段
    有 10 段物理完全一致却被判要修). 只有物理频谱真不同的段才值得处理.
    """
    hop_t = HOP / SR16
    kept, dropped = [], []
    for s0, s1 in segs_t:
        a, b = int(s0 / hop_t) * HOP, int(s1 / hop_t) * HOP
        # 不向两边借窗：错点常落在音符边界(如 85.78 是 85.56-85.78 的结束点),
        # 借窗会把窗口挪到前一个正确音符上, 误判为"一致"而漏掉真错点.
        cv = physical_truth(c16, a, b, sr)
        ov = physical_truth(o16, a, b, sr)
        d = 1200 * np.log2(max(cv, 1) / max(ov, 1)) if cv > 0 and ov > 0 else 0.0
        # 带外判据：翻唱物理基频落在人声合理带(280-750Hz)外、原唱在带内,
        # 即使短窗因跨音读到邻音使 d 不大, 也判为错(实测 898/312/374Hz 错点).
        out_of_band = (cv > 0 and ov > 0 and (cv < 280 or cv > 750)
                       and 280 <= ov <= 750)
        if abs(d) > thr or out_of_band:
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


def patch_vocal_with_orig(cover, orig, segs, sr, fade_ms=15):
    """干声域替换：问题段的翻唱人声换成原唱人声, 等功率淡化."""
    n = min(len(cover), len(orig))
    y = cover[:n].astype(np.float64).copy()
    o = orig[:n].astype(np.float64)
    for s0, s1 in segs:
        a = int(s0 * sr); b = min(n, int(s1 * sr))
        if b <= a:
            continue
        seglen = b - a
        fade = max(1, min(int(fade_ms * sr / 1000.0), int(0.25 * seglen)))
        # 默认整段用原曲(wo=1), 两端才淡入翻唱. 之前初始化反了(wc=1,wo=0)
        # 导致中间全是翻唱, 替换根本没生效——这是所有"改了没用"的根因.
        wc = np.zeros(seglen); wo = np.ones(seglen)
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
        y[a:b] = cover[a:b] * wc + o[a:b] * wo
    return y


def patch_with_raw(base, raw, segs, sr, fade_ms=15):
    """成品域: 问题段用原曲替换, 等功率 cos/sin 交叉淡化.

    淡化固定 15ms(不再用 45% 段长)：短段(0.2s)若两端各淡化45%, 中间只剩10%
    纯原曲, 替换进去的原曲被压弱(corr只有0.5), 错点音高仍偏.
    """
    n = min(len(base), len(raw)); base, raw = base[:n], raw[:n]
    y = base.copy()
    for s0, s1 in segs:
        a = int(s0 * sr); b = min(n, int(s1 * sr))
        if b <= a:
            continue
        seglen = b - a
        fade = max(1, min(int(fade_ms * sr / 1000.0), int(0.25 * seglen)))
        wc = np.zeros(seglen); wo = np.ones(seglen)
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
    ap.add_argument("--notes", default="",
                    help="GAME音符json：提供则用音符边界物理扫描抓音高错点"
                         "(比A/B/C检测器准, 抓到全部14个高频错点)")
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
        # 关键：注入后干声才是真正要交付的音频. 检测和物理验证都必须基于它,
        # 否则看不到"注入制造的新错误"(实测 85.78s 原唱490->注入898Hz).
        if a.cover_injected:
            inject, _ = rd(a.cover_injected, sr)
            n0 = min(len(cover), len(inject))
            cover = inject[:n0].copy()
            cov16 = rd(a.cover_injected, SR16)[0]
            cover44 = rd(a.cover_injected, SR)[0]
        hop_t = HOP / SR16
        if a.notes:
            # 主判据：GAME音符边界物理扫描(精准, 抓全部高频错点)
            segsA = scan_notes_physical(cov16, orig16, a.notes, thr=a.phys_thr)
            # C 补窄仍用原逻辑(没声音时物理扫描读不到)
            Lc = min(len(cov16), len(orig16))
            fcn = np.asarray(safe_infer(rmvpe(), cov16[:Lc].astype(np.float32), thred=0.03))
            fon = np.asarray(safe_infer(rmvpe(), orig16[:Lc].astype(np.float32), thred=0.03))
            rcn = librosa.feature.rms(y=cov16[:Lc], frame_length=1024, hop_length=HOP).squeeze()
            ron = librosa.feature.rms(y=orig16[:Lc], frame_length=1024, hop_length=HOP).squeeze()
            N2 = min(len(fcn), len(fon), len(rcn), len(ron))
            Cn = (fon[:N2] > 0) & (ron[:N2] > 0.02) & ((fcn[:N2] <= 0) | (rcn[:N2] < 0.25 * ron[:N2]))
            segsB = []; segsC = merge(Cn, hop_t)
            stats = {"note_scan": len(segsA), "C_frames": int(Cn.sum())}
            segsRaw = sorted(segsA + segsC)
        else:
            A, B, C, stats = detect(cov16, orig16, cover44, orig44, a.tune_th)
            segsA = merge(A, hop_t); segsB = merge(B, hop_t); segsC = merge(C, hop_t)
            segsRaw = merge(A | B | C, hop_t)
        if a.notes:
            # notes 模式：scan_notes_physical 本身就是精确物理判据, 不要再二次验证
            # (二次验证用固定窗跨音会把真错点误丢, 如 109.47 明明覆盖却被丢).
            segsAll, dropped = segsRaw, []
        else:
            # 物理谐波列二次验证：丢掉检测器假警(翻唱/原唱物理音高其实一致)
            segsAll, dropped = physical_verify(cov16, orig16, segsRaw, thr=a.phys_thr)
            # C(没唱出来) 无需物理验证——没声音时谐波列读不到, 这类直接补窄.
            for sg in dropped:
                for cs in segsC:
                    if cs[0] <= sg[0] + 0.05 and cs[1] >= sg[1] - 0.05:
                        segsAll.append(sg); break
        segsAll.sort()
        # 最后闸门: 段中心 50ms 窗翻唱贴原唱(<150c) -> 这段本来就唱对,
        # 删掉避免误替(用户反馈"原本没问题的地方被错误替换").
        # 真错段中心差>250c, 不受影响; C(没唱出来)段无F0, 豁免.
        segC_set = set(segsC)
        gate_kept = []
        for sg in segsAll:
            if sg in segC_set:
                gate_kept.append(sg); continue
            c0, c1 = sg
            mid = (c0 + c1) / 2.0
            if c1 - c0 < 0.08:
                gate_kept.append(sg); continue
            # 多数窗投票(不用段中心单点): 边界错点的中心可能读到邻音真值
            # (109.47 中心对但段内多数窗错), 单点会误删真错段.
            ok = bad = 0
            WW = int(0.05 * SR16)
            for cc in range(int(c0 * SR16), max(int(c0 * SR16), int(c1 * SR16) - WW), WW):
                cv = physical_truth(cov16, cc, cc + WW, SR16)
                ov = physical_truth(orig16, cc, cc + WW, SR16)
                if cv > 0 and ov > 0:
                    if abs(1200 * np.log2(cv / ov)) < 150: ok += 1
                    else: bad += 1
            if ok >= 3 and ok > bad:
                continue   # 多数窗唱对 -> 不替换
            gate_kept.append(sg)
        segsAll = gate_kept
        # 合并重叠/相邻段：多段重叠会让交叉淡化叠加多次, 替换不彻底(corr只有0.5)
        merged_segs = []
        for s0, s1 in segsAll:
            if merged_segs and s0 <= merged_segs[-1][1] + 0.03:
                merged_segs[-1] = (merged_segs[-1][0], max(s1, merged_segs[-1][1]))
            else:
                merged_segs.append((s0, s1))
        segsAll = merged_segs
        # 干声域替换：把问题段的翻唱人声换成原唱人声(同sr44100, 同域),
        # 再按正常系数混伴奏. 不在成品域动raw——那样伴奏配比不一致(rms错配).
        cover = patch_vocal_with_orig(cover, orig_bs, segsAll, sr)
        base, coef = mix_base(cover, ins, orig_bs, raw, sr)
        y = base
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
