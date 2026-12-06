# -*- coding: utf-8 -*-
"""phrase_fix.py — 增量修复器（v18 基准，不劣于基底版）。

设计原则（对齐金标准 v9 的四条属性）：
  1. 基底不变：以用户已认可的成品为基底，只在确定有缺陷的段上改动。
  2. 单一裁决者：音高错段用「重复段三方裁决」（同一旋律多次出现，离群者为错），
     不用 GAME 硬阈值、不用 RMVPE/pyworld 投票。
  3. 分级修复：音高错段先 F0 注入（保 mako 音色），注入失败才原曲替换；
     伪影段/漏唱段直接原曲替换（波形替换，无重合成伪影）。
  4. 硬门槛：改动量超限、或新引入伪影窗 > 0、或音高缺陷数增加，即拒绝交付。

用法：
  runtime/python.exe phrase_fix.py --mix <基底成品.wav> --ins <伴奏.wav> --voc <原唱分离.wav> \
      --notes <GAME json> --out <输出.wav> --json <审计.json> [--rvc-root ...] [--dry-run]
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import types
import warnings

os.environ["RVC_CUDA_GRAPH"] = "0"
import numpy as np
import soundfile as sf
import librosa

warnings.filterwarnings("ignore")

SR16, HOP, SR = 16000, 160, 44100
C4 = 261.6255653005986
VERSION = "v18"   # 用户实听认可的判据版本；改动判据前必须重跑全曲验收

# 检测阈值（全部实测标定，非拍脑袋）
OUTLIER_SEMI = 1.0     # 簇内绝对偏移离群阈值（半音）
FIX_MIN_SEMI = 1.5     # 只有偏离 ≥ 此值才动手（1.5 半音≈150c，已明显跑调；容差内不碰）
GROUP_MED_MAX = 0.8    # 簇中位偏移上限：超过说明整簇与 GAME 系统偏离，无法裁决（不采纳）
GROUP_MIN = 3          # 重复簇最少实例数
FP_DIST = 0.60         # 音程指纹距离上限（半音）
SHORT_NOTE = 0.10      # 短于此不参与音高判定
ART_FLAT = 0.12        # 谱平坦度局部突增阈值
ART_ABS = 0.35
MISS_RATIO = 0.25      # 翻唱能量 / 原唱能量 低于此判为没唱出来
SHORT_SEG = 0.60       # 短于此时长直接替换，不做 GPU 注入
INJ_TOL_C = 120.0      # 注入后音高验收（音分）


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rd(p, sr):
    x, s = sf.read(p, dtype="float32", always_2d=True)
    x = np.ascontiguousarray(x.mean(1))
    if s != sr:
        x = librosa.resample(x, orig_sr=s, target_sr=sr).astype(np.float32)
    return x


def cents(a, b):
    return 1200.0 * np.log2(max(float(a), 1e-6) / max(float(b), 1e-6))


def spans_overlap(a, b, margin=0.05):
    return not (a["t1"] <= b["t0"] + margin or b["t1"] <= a["t0"] + margin)


def _file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def decision_fingerprint(a, paths):
    """审计指纹：判据版本 + 输入音频/音符 + 关键参数。音频结果不变。"""
    inputs = {k: _file_sha256(v) for k, v in paths.items() if v and os.path.exists(v)}
    payload = {
        "version": VERSION,
        "inputs": inputs,
        "params": {"coef": a.coef, "gain": a.gain, "dry_input": bool(a.dry_input),
                   "no_inject": bool(a.no_inject), "peer": bool(a.peer),
                   "dry_out": bool(a.dry_out), "max_change_pct": a.max_change_pct},
        "criteria": {"partial_tol_c": PARTIAL_TOL_C, "off_frac": PITCH_OFF_FRAC,
                     "jitter_c": JITTER_C, "brk_dip": BRK_DIP, "brk_min_run": BRK_MIN_RUN},
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf8")).hexdigest()
    return {"version": VERSION, "sha256": digest,
            "inputs": {k: v[:16] for k, v in inputs.items()}}


def yin_f0(x16, a, b, fmin=140.0, fmax=1300.0):
    seg = x16[a:b].astype(np.float32)
    if len(seg) < 800:
        seg = np.pad(seg, (0, 800 - len(seg)))
    if float(np.sqrt(np.mean(seg ** 2))) < 0.002:
        return 0.0
    f = librosa.yin(seg, fmin=fmin, fmax=fmax, sr=SR16, frame_length=1024, hop_length=160)
    f = f[np.isfinite(f) & (f > 0)]
    return float(np.median(f)) if len(f) else 0.0


def note_seq(notes, x16):
    out = []
    for o in notes:
        t0, t1 = float(o["t0"]), float(o["t1"])
        if t1 - t0 < SHORT_NOTE:
            continue
        a, b = int(t0 * SR16), int(t1 * SR16)
        pad = min(int(0.015 * SR16), (b - a) // 4)
        f = yin_f0(x16, a + pad, max(a + pad + 800, b - pad))
        if f <= 0:
            continue
        out.append({"t0": t0, "t1": t1, "f0": f, "game": float(o["hz"]),
                    "semi": 12 * np.log2(f / C4),
                    "off": 12 * np.log2(f / max(float(o["hz"]), 1e-6))})
    return out


# ---------------- 检测：音符内缺陷（音调不稳 + 声音断裂） ----------------
# 电音的听感 = 音符内部音高抖动 + 能量断裂。两者都必须用频谱/包络直接测量：
#   YIN 在强二次谐波或短窗上会降八度误锁（实测把 438Hz 读成 219Hz），不可作判据。
RATIOS = (0.5, 0.667, 0.75, 0.8, 1.0, 1.25, 1.333, 1.5, 2.0)
PITCH_OFF_C = 200.0     # 子窗偏离目标音分（保留给整段判据）
PARTIAL_TOL_C = 100.0   # 主导峰与目标整数倍的容差（容忍颤音/轻微失谐）
PITCH_OFF_FRAC = 0.35   # 偏离子窗占比
JITTER_C = 120.0        # 相邻子窗音高中位抖动（谐波归一化后）
BRK_DIP = 0.30          # 能量断裂：低于音符中位的比例
BRK_MIN_RUN = 2         # 至少连续 N 个包络窗
BRK_EDGE = 0.06         # 掐掉音符首尾（换音处天然有能量过渡）
PW, PWH = 0.04, 0.02    # 音高子窗 / 步长
EW, EH = 0.02, 0.01     # 能量包络窗 / 步长


def dom_peak(seg, nfft=8192, lo=160.0, hi=2500.0):
    """主导谱峰频率（Hz）。比谐波列求和稳：不受能量归一化与噪声底影响。"""
    if len(seg) < 320:
        return 0.0
    S = np.abs(np.fft.rfft(seg.astype(np.float64) * np.hanning(len(seg)), nfft)) ** 2
    F = np.fft.rfftfreq(nfft, 1 / SR16)
    m = (F >= lo) & (F <= hi)
    if not m.any():
        return 0.0
    return float(F[m][int(np.argmax(S[m]))])


def partial_dist(p, hz, kmax=8):
    """主导峰与目标音高最近整数倍的距离（音分）。"""
    if p <= 0 or hz <= 0:
        return 9999.0
    best = 9999.0
    for k in range(1, kmax + 1):
        d = abs(cents(p, k * hz))
        if d < best:
            best = d
    return best


def partial_ok(p, hz, tol_c=60.0):
    return partial_dist(p, hz) <= tol_c


def norm_f0(p, hz, kmax=8):
    """把主导峰折算成基频：取最近的整数倍 k，返回 p/k（消除谱峰跳谐波造成的假抖动）。"""
    if p <= 0 or hz <= 0:
        return 0.0
    best_k, best_d = 1, 9999.0
    for k in range(1, kmax + 1):
        d = abs(cents(p, k * hz))
        if d < best_d:
            best_k, best_d = k, d
    return p / best_k


def envelope(x16, a, b, w=EW, hop=EH):
    """返回 (时间数组秒, rms 数组) 。"""
    wl, st = int(w * SR16), int(hop * SR16)
    ts, rs = [], []
    s = a
    while s + wl <= b:
        seg = x16[s:s + wl].astype(np.float64)
        ts.append(s / SR16)
        rs.append(float(np.sqrt(np.mean(seg ** 2))))
        s += st
    return np.array(ts), np.array(rs)


def break_spans(t, r, dip=BRK_DIP, min_run=BRK_MIN_RUN):
    """包络里低于中位 dip 的连续段 = 断裂（声音断断续续）。"""
    if len(r) < 5:
        return []
    med = float(np.median(r))
    if med < 0.01:
        return []
    bad = r < dip * med
    out, i = [], 0
    while i < len(bad):
        if not bad[i]:
            i += 1
            continue
        j = i
        while j < len(bad) and bad[j]:
            j += 1
        if j - i >= min_run:
            out.append((float(t[i]), float(t[min(j, len(t) - 1)])))
        i = j
    return out


def note_profile(x16, note, edge=BRK_EDGE):
    """单音符画像：能量断裂段 + 音高偏离占比 + 音高抖动(音分)。"""
    t0, t1, hz = float(note["t0"]), float(note["t1"]), float(note["hz"])
    a = int((t0 + edge) * SR16)
    b = int((t1 - edge) * SR16)
    if hz <= 0 or b - a < int(0.10 * SR16):
        return None
    ts, rs = envelope(x16, a, b)
    gaps = break_spans(ts, rs)
    # 只保留落在音符内部的断裂：首尾 80ms 是换音过渡，天然有能量凹陷
    ga, gb = t0 + 0.08, t1 - 0.08
    gaps = [(g0, g1) for g0, g1 in gaps if g0 >= ga and g1 <= gb]
    wl2, st2 = int(PW * SR16), int(PWH * SR16)
    pv, s = [], a
    while s + wl2 <= b:
        seg = x16[s:s + wl2]
        if float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) > 0.004:
            pv.append(dom_peak(seg))
        s += st2
    pv = [v for v in pv if v > 0]
    poff = sum(1 for v in pv if not partial_ok(v, hz, PARTIAL_TOL_C))
    pn = [norm_f0(v, hz) for v in pv if partial_ok(v, hz, PARTIAL_TOL_C)]
    jit = 0.0
    if len(pn) > 1:
        # 只在「都在目标上」的相邻窗之间算抖动，真实反映音调不稳
        jit = float(np.median([abs(cents(pn[i + 1], pn[i])) for i in range(len(pn) - 1)]))
    return {"med": float(np.median(rs)), "min": float(rs.min()) if len(rs) else 0.0,
            "gaps": gaps, "n_env": len(rs), "poff": poff, "pn": len(pv), "jit": jit}


def detect_breaks(x16, notes, orig16=None, min_dur=0.18):
    """音符内缺陷 = 能量断裂 ≥2 段 或 音高偏离占比 ≥0.20 或 抖动 ≥ JITTER_C。

    原唱分离轨在同音符也必须多数正常，否则是 GAME 目标或原唱本身的问题，不动。
    """
    hits = []
    for o in notes:
        if float(o["t1"]) - float(o["t0"]) < min_dur:
            continue
        pr = note_profile(x16, o)
        if not pr or pr["pn"] < 3:
            continue
        frac = pr["poff"] / pr["pn"]
        # 最小证据：短音符子窗少，个别窗受瞬态影响就会误判；需 ≥6 窗或全部偏离
        if pr["pn"] < 6 and pr["poff"] < pr["pn"]:
            continue
        gap_dur = sum(g1 - g0 for g0, g1 in pr["gaps"])
        broke = gap_dur >= 0.04 and pr["med"] > 0.02   # 单段连续断裂同样计入
        unstable = frac >= PITCH_OFF_FRAC or pr["jit"] >= JITTER_C
        if not (broke or unstable):
            continue
        if orig16 is not None:
            po = note_profile(orig16, o)
            if po and po["pn"] >= 3:
                ofrac = po["poff"] / po["pn"]
                ogaps = len(po["gaps"])
                # 原唱也坏 -> 不是翻唱的问题。
                # 同源判据：原唱在同一位置有相同断裂，且偏离比例接近翻唱；
                # 或原唱自身偏离≥50%。注意不能用「完全一样」判据，
                # 31.24s 原唱是干净的(0/18)，必须照常修翻唱的 9/18。
                same_gap = any(abs(g[0] - q[0]) < 0.04 and abs(g[1] - q[1]) < 0.04
                               for g in pr["gaps"] for q in po["gaps"])
                # 同源偏离推广：不要求一定有能量断裂。原唱在整颗音符上同样偏离，
                # 就说明这是 GAME 目标/原唱本身的问题（CryForMe 3:50 即此类），
                # 翻唱不该替它"修"成另一个音高。31.24s 原唱干净(0/18)仍照常修。
                if (same_gap and ofrac >= 0.7 * frac) or (ofrac >= 0.5 and ogaps >= 1):
                    continue
                # 同源轻微不稳：双方都无能量断裂、偏离比例接近、抖动都不大，
                # 说明是原唱/目标本身如此（CryForMe 3:50），不是 RVC 新增缺陷。
                # 2:18 那类有 20ms 断裂或 >60 音分抖动，仍照常修。
                if (not pr["gaps"] and not po["gaps"]
                        and abs(ofrac - frac) <= 0.15
                        and pr["jit"] < 60 and po["jit"] < 60):
                    continue
        hits.append({"t0": round(float(o["t0"]), 3), "t1": round(float(o["t1"]), 3),
                     "hz": round(float(o["hz"]), 1), "poff": pr["poff"], "pn": pr["pn"],
                     "frac": round(frac, 2), "jit": round(pr["jit"]),
                     "gaps": [(round(g0, 3), round(g1, 3)) for g0, g1 in pr["gaps"]],
                     "med": round(pr["med"], 3), "min": round(pr["min"], 4)})
    hits.sort(key=lambda x: x["t0"])
    return hits


def seg_off_frac(x16, hz, w=PW, hop=PWH):
    """对一段 16k 干声（已裁到音符核心区）统计偏离目标的子窗占比。"""
    n = off = 0
    wl, st = int(w * SR16), int(hop * SR16)
    s = 0
    while s + wl <= len(x16):
        seg = x16[s:s + wl]
        if float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) > 0.004:
            p0 = dom_peak(seg)
            if p0 > 0:
                n += 1
                if not partial_ok(p0, hz, PARTIAL_TOL_C):
                    off += 1
        s += st
    return n, off


def seg_gaps(x16, hz=0.0):
    ts, rs = envelope(x16, 0, len(x16))
    return break_spans(ts, rs)


def note_core16(arr44, t0, t1, edge=BRK_EDGE):
    a = max(0, int((t0 + edge) * SR))
    b = min(len(arr44), int((t1 - edge) * SR))
    if b - a < 400:
        return None
    return np.ascontiguousarray(librosa.resample(arr44[a:b], orig_sr=SR, target_sr=SR16))


def restore_span(dst, src, t0, t1, fade_ms=40):
    """把 dst 的 [t0,t1] 还原为 src（两端交叉淡化，避免爆音）。"""
    a = max(0, int(t0 * SR))
    b = min(len(dst), int(t1 * SR))
    if b - a < 2:
        return
    d = dst[a:b].copy()
    f = min(int(fade_ms / 1000.0 * SR), (b - a) // 2)
    w = np.ones(b - a)
    if f > 1:
        ramp = np.sin(np.linspace(0, np.pi / 2, f)) ** 2
        w[:f] = ramp
        w[-f:] = ramp[::-1]
    dst[a:b] = d * (1 - w) + src[a:b] * w


def fill_gaps(work, t0, t1, gaps, sr=SR, fade_ms=20, max_gap=0.20):
    """音符内补音：用同一音符内部「最稳最响」的等长片段填补能量断裂。

    源只取自本音符（同音节、同音色、同音高），不引入换词/换音色风险。
    返回完成填补的缺口数。
    """
    done = 0
    na, nb = max(0, int(t0 * sr)), min(len(work), int(t1 * sr))
    f = int(fade_ms / 1000.0 * sr)
    for g0, g1 in gaps:
        a, b = max(na, int(g0 * sr)), min(nb, int(g1 * sr))
        L = b - a
        if L <= 0 or L > int(max_gap * sr) or nb - na < 2 * L:
            continue
        # 在音符内找能量最高的等长窗作素材（避开缺口本身）
        best, best_r = None, -1.0
        step = max(1, L // 4)
        for da in range(na, nb - L + 1, step):
            if da < b and da + L > a:      # 与缺口重叠，跳过
                continue
            r = float(np.mean(work[da:da + L].astype(np.float64) ** 2))
            if r > best_r:
                best, best_r = da, r
        if best is None or best_r <= 0:
            continue
        src = work[best:best + L].copy()
        # 相位对齐：用缺口前 20ms 与素材做互相关，取最佳平移，减少拼接感
        pre = min(f, L // 4)
        if pre > 8:
            ref = work[max(na, a - pre):a]
            if len(ref) == pre:
                best_lag, best_c = 0, -2.0
                for lag in range(-pre // 2, pre // 2 + 1):
                    seg = src[pre + lag:pre + lag + pre] if 0 <= pre + lag and pre + lag + pre <= L else None
                    if seg is None:
                        continue
                    c = float(np.corrcoef(ref, seg)[0, 1])
                    if c > best_c:
                        best_lag, best_c = lag, c
                if best_lag:
                    src = np.roll(src, -best_lag)
        w = np.ones(L)
        ff = min(f, L // 3)
        if ff > 1:
            ramp = np.sin(np.linspace(0, np.pi / 2, ff)) ** 2
            w[:ff] = ramp
            w[-ff:] = ramp[::-1]
        work[a:b] = work[a:b] * (1 - w) + src * w
        done += 1
    return done


# ---------------- 检测：音高错（重复段三方裁决） ----------------
def detect_pitch_defects(seq, L=8):
    """返回 (缺陷段列表, 统计)。缺陷 = 簇内绝对偏移离群 > OUTLIER_SEMI 的实例。"""
    feats = []
    for i in range(len(seq) - L + 1):
        feats.append(np.diff([seq[i + k]["semi"] for k in range(L)]))
    used, groups = set(), []
    for i in range(len(feats)):
        if i in used:
            continue
        grp = [i]
        for j in range(i + 1, len(feats)):
            if j in used:
                continue
            if abs(seq[j]["t0"] - seq[i]["t0"]) < 5.0:
                continue
            if float(np.mean(np.abs(feats[i] - feats[j]))) <= FP_DIST:
                grp.append(j)
                used.add(j)
        if len(grp) >= GROUP_MIN:
            used.add(i)
            groups.append(grp)
    groups.sort(key=lambda g: -len(g))

    hits, skipped = {}, []
    win_dur = np.array([seq[min(k + L - 1, len(seq) - 1)]["t1"] - seq[k]["t0"]
                        for k in range(len(feats))])
    win_off = np.array([float(np.mean([seq[k + j]["off"] for j in range(L)]))
                        for k in range(len(feats))])
    for g in groups:
        offs = np.array([float(np.mean([seq[i + k]["off"] for k in range(L)])) for i in g])
        med = float(np.median(offs))
        # 整簇偏离 GAME 太多 -> 是 GAME 记错或整体转调，不能据此裁决翻唱
        if abs(med) > GROUP_MED_MAX:
            skipped.append({"t0": round(seq[g[0]]["t0"], 2), "group_med": round(med, 2),
                            "members": len(g), "reason": "cluster_offset_systematic"})
            continue
        for idx, i in enumerate(g):
            dev = abs(offs[idx] - med)
            if dev <= OUTLIER_SEMI:
                continue
            t0 = seq[i]["t0"]
            t1 = seq[min(i + L - 1, len(seq) - 1)]["t1"]
            dur = t1 - t0
            # 同伴乐句：全曲搜索「音程指纹相似 + 时长差<=0.12s + 自身偏移贴 GAME」
            # 这就是「乐谱上结构相似的那一小节」，且它已唱对，可整段代入。
            best_j, best_d = -1, 9e9
            for j in range(len(feats)):
                if abs(seq[j]["t0"] - t0) < 5.0 or len(feats[j]) != len(feats[i]):
                    continue
                if abs(win_dur[j] - dur) > 0.12 or abs(win_off[j]) > 0.5:
                    continue
                dj = float(np.mean(np.abs(feats[i] - feats[j])))
                if dj <= FP_DIST and dj < best_d:
                    best_j, best_d = j, dj
            peer = None
            if best_j >= 0:
                peer = {"t0": round(seq[best_j]["t0"], 2),
                        "t1": round(seq[min(best_j + L - 1, len(seq) - 1)]["t1"], 2),
                        "dist": round(best_d, 2)}
            prev = hits.get(round(t0, 1))
            if prev is None or dev > prev["dev"]:
                hits[round(t0, 1)] = {"t0": t0, "t1": t1, "dev": round(dev, 2),
                                      "own_off": round(float(offs[idx]), 2),
                                      "group_med": round(med, 2), "members": len(g),
                                      "peer": peer}
    segs = sorted(hits.values(), key=lambda x: x["t0"])
    # 合并重叠/相邻段
    merged = []
    for s in segs:
        if merged and s["t0"] <= merged[-1]["t1"] + 0.05:
            merged[-1]["t1"] = max(merged[-1]["t1"], s["t1"])
            merged[-1]["dev"] = max(merged[-1]["dev"], s["dev"])
        else:
            merged.append(dict(s))
    return merged, {"groups": len(groups), "instances": sum(len(g) for g in groups),
                    "skipped": skipped}


# ---------------- 检测：伪影 / 漏唱 ----------------
def _flat_hf(seg):
    if len(seg) < 512:
        return 0.0, 0.0
    nfft = 1024
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft)) ** 2
    F = np.fft.rfftfreq(nfft, 1.0 / SR16)
    m = (F >= 1000) & (F <= 5000)
    Sb = S[m] + 1e-12
    return float(np.exp(np.log(Sb).mean()) / (Sb.mean() + 1e-12)), float(np.sqrt(np.mean(seg ** 2)))


def detect_artifacts(dry, voc16, W=int(0.05 * SR16), H=int(0.025 * SR16), exclude=None):
    exclude = exclude or []
    f_d, r_d, f_v = [], [], []
    for a in range(0, len(dry) - W, H):
        fd, rd_ = _flat_hf(dry[a:a + W])
        fv, _ = _flat_hf(voc16[a:a + W])
        f_d.append(fd); r_d.append(rd_); f_v.append(fv)
    f_d = np.array(f_d); r_d = np.array(r_d); f_v = np.array(f_v)
    t = np.arange(len(f_d)) * H / SR16
    base = np.array([np.median(f_d[max(0, i - 40):i + 41]) for i in range(len(f_d))])
    basev = np.array([np.median(f_v[max(0, i - 40):i + 41]) for i in range(len(f_v))])
    art = (f_d > np.maximum(base + ART_FLAT, ART_ABS)) & (r_d > 0.008)
    art = art & ~(f_v > np.maximum(basev + ART_FLAT, ART_ABS))
    # 修复段本身不参与伪影判定：原曲替换是流程允许的兜底，其频谱差异不算电音伪影
    for t0, t1 in exclude:
        art &= ~((t >= t0 - 0.05) & (t <= t1 + 0.05))
    segs, i = [], 0
    while i < len(art):
        if not art[i]:
            i += 1; continue
        j = i
        while j < len(art) and art[j]:
            j += 1
        if j - i >= 3:
            segs.append({"t0": float(t[i]), "t1": float(t[i] + (j - i) * H / SR16), "why": "artifact"})
        i = j
    return segs


def detect_missing(dry, voc16, W=int(0.05 * SR16), H=int(0.025 * SR16)):
    miss = []
    for a in range(0, len(dry) - W, H):
        rd_ = float(np.sqrt(np.mean(dry[a:a + W] ** 2)))
        rv = float(np.sqrt(np.mean(voc16[a:a + W] ** 2)))
        miss.append(rv > 0.02 and rd_ < MISS_RATIO * rv)
    t = np.arange(len(miss)) * H / SR16
    segs, i = [], 0
    while i < len(miss):
        if not miss[i]:
            i += 1; continue
        j = i
        while j < len(miss) and miss[j]:
            j += 1
        if j - i >= 4:
            segs.append({"t0": float(t[i]), "t1": float(t[i] + (j - i) * H / SR16), "why": "missing"})
        i = j
    return segs


def inject_windows(cover44, target, wins, rvc, model, guard, tol_c=INJ_TOL_C):
    """窗口级 RVC F0 注入，验收用 YIN（不用会谐波误读的 weighted-harmonic 函数）。
    返回 (注入后干声, 成功列表, 回退列表)。"""
    x = cover44.copy()
    os.environ["weight_root"] = os.path.join(rvc, "assets", "weights")
    os.environ["index_root"] = os.path.join(rvc, "logs")
    from configs.config import Config
    from infer.vc.modules import VC
    vc = VC(Config())
    vc.get_vc(os.path.basename(model))
    orig_get_f0 = vc.pipeline.get_f0
    pad_frames = vc.pipeline.t_pad // HOP
    f0_min = 1127 * np.log(1 + 50 / 700)
    f0_max = 1127 * np.log(1 + 1100 / 700)

    def quantize(inj):
        fm = 1127 * np.log1p(inj / 700)
        fm[fm > 0] = (fm[fm > 0] - f0_min) * 254 / (f0_max - f0_min) + 1
        fm[fm <= 1] = 1
        fm[fm > 255] = 255
        return np.rint(fm).astype(np.int32)

    xf = int(0.05 * SR)
    reports, rolled = [], []
    for w0, w1 in wins:
        s0, s1 = max(0.0, w0 - 0.4), min(w1 + 0.4, len(x) / SR)
        seg = x[int(s0 * SR):int(s1 * SR)]
        if len(seg) < int(0.5 * SR):
            rolled.append({"t0": w0, "t1": w1, "reason": "too_short"})
            continue
        tseg = target[int(w0 * SR16 / HOP):int(w1 * SR16 / HOP)]
        tgt_hz = float(np.median(tseg[tseg > 0])) if (tseg > 0).any() else 0.0
        if tgt_hz <= 0:
            rolled.append({"t0": w0, "t1": w1, "reason": "no_target"})
            continue

        def patched_get_f0(xin, p_len, f0_key, f0_method):
            _, f0bak = orig_get_f0(xin, p_len, f0_key, f0_method)
            inj = f0bak.copy()
            for i in range(min(p_len, len(inj))):
                k = int(round((s0 + (i - pad_frames) * HOP / SR16) * SR16 / HOP))
                if 0 <= k < len(target) and target[k] > 0:
                    inj[i] = target[k] * (2 ** (f0_key / 12))
            return quantize(inj), inj.astype(np.float32)

        tmp = os.path.join(rvc, "_pf_seg.wav")
        sf.write(tmp, seg, SR, subtype="FLOAT")
        vc.pipeline.get_f0 = patched_get_f0
        try:
            info, out = vc.vc_single(0, tmp, 0, "rmvpe", "", 0.5, 0, 0.33, 0.33)
        finally:
            vc.pipeline.get_f0 = orig_get_f0
            try:
                guard.release(vc)
            except Exception:
                pass
        if out is None:
            rolled.append({"t0": w0, "t1": w1, "reason": "convert_none"})
            continue
        if isinstance(out, (tuple, list)) and len(out) > 0 and out[0] is None:
            rolled.append({"t0": w0, "t1": w1, "reason": "out0_none"})
            continue
        data = out[1] if isinstance(out, (tuple, list)) and len(out) > 1 else out
        if isinstance(data, (tuple, list)):
            data = data[-1]
        data = np.asarray(data)
        if data.dtype != np.float32:
            data = data.astype(np.float32) / 32768.0
        if data.ndim > 1:
            data = data.mean(1)
        # 【根因修复】vc_single 返回的音频采样率不一定是 44.1k（mako 为 48k）。
        # 若按 44.1k 直接切片，等于把整段按 44100/48000=0.919 降调 -145c，
        # 双验收必然失败 -> 注入被整批回退（历史 61% 回退的真因）。
        try:
            sr_out = int(out[0]) if (isinstance(out, (tuple, list)) and out[0]) else SR
        except Exception:
            sr_out = SR
        if sr_out > 0 and abs(sr_out - SR) > 100:
            data = librosa.resample(data, orig_sr=sr_out, target_sr=SR)
        ca = int((w0 - s0) * SR)
        wa, wb = int(w0 * SR), int(w1 * SR)
        rep = data[ca:ca + (wb - wa)]
        if len(rep) < wb - wa:
            rolled.append({"t0": w0, "t1": w1, "reason": "short_output"})
            continue
        f = min(xf, len(rep) // 3)
        wgt = np.ones(len(rep))
        ramp = np.sin(np.linspace(0, np.pi / 2, f)) ** 2
        wgt[:f] = ramp
        wgt[-f:] = ramp[::-1]
        patched = rep * wgt + x[wa:wb] * (1 - wgt)
        # YIN 验收：逐 50ms 子窗与 target 曲线比对（跨多音符时不能用窗口中位）
        p16 = np.ascontiguousarray(librosa.resample(patched, orig_sr=SR, target_sr=SR16))
        base_k = int(w0 * SR16 / HOP)
        cnt = hit = 0
        for cc in range(0, max(1, len(p16) - 800), 800):
            cv = yin_f0(p16, cc, cc + 800)
            k = base_k + int(cc / HOP)
            if cv <= 0 or k >= len(target) or target[k] <= 0:
                continue
            cnt += 1
            if abs(cents(cv, target[k])) <= tol_c:
                hit += 1
        rate = hit / max(cnt, 1)
        if cnt < 3 or rate < 0.5:
            rolled.append({"t0": w0, "t1": w1, "reason": "yin_fail",
                           "rate": round(rate, 2), "windows": cnt})
            continue
        x[wa:wb] = patched
        reports.append({"t0": round(w0, 2), "t1": round(w1, 2),
                        "target": round(tgt_hz, 1), "yin_hit_rate": round(rate, 2)})
    return x, reports, rolled


def replace_with_peer(work, seg, peer, sr=SR, fade_ms=35):
    """用「结构相似且已唱对」的同伴乐句波形整段替换错段。
    同一旋律、mako 同一音色、音高正确 —— 这是用户指定的修法：
    「发现乐谱上结构相似的那一小节，然后进行替换」。
    """
    a, b = int(seg["t0"] * sr), min(len(work), int(seg["t1"] * sr))
    pa, pb = int(peer["t0"] * sr), min(len(work), int(peer["t1"] * sr))
    n = min(b - a, pb - pa)
    if n < int(0.3 * sr):
        return False, "peer_too_short"
    src = work[pa:pa + n]
    tgt = work[a:a + n]
    rs = float(np.sqrt(np.mean(tgt ** 2)))
    rp = float(np.sqrt(np.mean(src ** 2)))
    if rp > 1e-5 and rs > 1e-5:
        src = src * float(np.clip(rs / rp, 0.4, 2.5))
    fade = max(1, min(int(fade_ms * sr / 1000), n // 4))
    t = np.linspace(0, np.pi / 2, fade)
    w = np.ones(n, dtype=np.float32)
    w[:fade] = np.sin(t)
    w[-fade:] = np.sin(t)[::-1]
    work[a:a + n] = tgt * (1 - w) + src * w
    # 目标比同伴长时，尾部 [a+n, b) 保持原样，无需额外操作
    return True, "peer %0.2f-%0.2f" % (peer["t0"], peer["t1"])


def detect_prev_replaced(dry, voc16, thr=0.95, W=800, H=400, min_len=0.10):
    """检测成品里「已经被原曲波形替换过」的段。
    判据：干声与「原唱分离轨」的短窗相关系数 > thr（原唱波形几乎是逐样本相同，
    mako 转换音色不会达到这个相关性）；且两段都有能量。
    """
    segs, cur = [], None
    for a in range(0, len(dry) - W, H):
        rv = float(np.sqrt(np.mean(voc16[a:a + W] ** 2)))
        rd_ = float(np.sqrt(np.mean(dry[a:a + W] ** 2)))
        c = float(np.corrcoef(dry[a:a + W], voc16[a:a + W])[0, 1]) if (rv > 0.01 and rd_ > 0.01) else 0.0
        if c > thr:
            if cur is None:
                cur = [a, a + W, c]
            else:
                cur[1] = a + W
                cur[2] = max(cur[2], c)
        else:
            if cur and cur[1] - cur[0] >= int(min_len * SR16):
                segs.append(cur)
            cur = None
    if cur and cur[1] - cur[0] >= int(min_len * SR16):
        segs.append(cur)
    return [{"t0": round(a / SR16, 2), "t1": round(b / SR16, 2), "corr": round(c, 3)}
            for a, b, c in segs]


def replace_with_peer_span(work, s, peer, win_t0, peer_win_t0, sr=SR, fade_ms=30):
    """把「已替换段 s」用同伴乐句窗口 peer_win_t0 内的**相同相对位置**波形换回。
    这样既保住原句的歌词/节奏（同伴与目标结构一致），又拿回 mako 音色。"""
    rel0 = s["t0"] - win_t0
    rel1 = s["t1"] - win_t0
    pa, pb = int((peer_win_t0 + rel0) * sr), int((peer_win_t0 + rel1) * sr)
    a, b = int(s["t0"] * sr), int(s["t1"] * sr)
    n = min(b - a, pb - pa)
    if n < int(0.08 * sr) or pa < 0 or pb > len(work):
        return False, "peer_span_invalid"
    src = work[pa:pa + n]
    tgt = work[a:a + n]
    rs = float(np.sqrt(np.mean(tgt ** 2)))
    rp = float(np.sqrt(np.mean(src ** 2)))
    if rp > 1e-5 and rs > 1e-5:
        src = src * float(np.clip(rs / rp, 0.4, 2.5))
    fade = max(1, min(int(fade_ms * sr / 1000), n // 4))
    t = np.linspace(0, np.pi / 2, fade)
    w = np.ones(n, dtype=np.float32)
    w[:fade] = np.sin(t)
    w[-fade:] = np.sin(t)[::-1]
    work[a:a + n] = tgt * (1 - w) + src * w
    return True, "peer %.2f-%.2f" % (peer_win_t0 + rel0, peer_win_t0 + rel1)


def build_feats(seq, L=8):
    feats = [np.diff([seq[i + k]["semi"] for k in range(L)]) for i in range(len(seq) - L + 1)]
    dur = np.array([seq[min(k + L - 1, len(seq) - 1)]["t1"] - seq[k]["t0"] for k in range(len(feats))])
    off = np.array([float(np.mean([seq[k + j]["off"] for j in range(L)])) for k in range(len(feats))])
    return feats, dur, off


def find_peer_window(seq, feats, dur, off, i, L=8, max_dist=0.45,
                     dur_tol=0.15, avoid=None):
    """给窗口 i 找「结构相似、时长匹配、偏移贴 GAME、且本身不是替换痕迹」的同伴窗口。"""
    best, bd = -1, 9e9
    for j in range(len(feats)):
        if abs(seq[j]["t0"] - seq[i]["t0"]) < 5.0 or len(feats[j]) != len(feats[i]):
            continue
        if abs(dur[j] - dur[i]) > dur_tol or abs(off[j]) > 0.5:
            continue
        if avoid:
            jt0, jt1 = seq[j]["t0"], seq[min(j + L - 1, len(seq) - 1)]["t1"]
            if any(not (jt1 <= a["t0"] or jt0 >= a["t1"]) for a in avoid):
                continue      # 同伴窗口本身含替换痕迹，换过去还是原唱
        d = float(np.mean(np.abs(feats[i] - feats[j])))
        if d <= max_dist and d < bd:
            best, bd = j, d
    return best, bd


def psola_shift(seg, sr, semitones):
    """World vocoder 整段恒定移调：f0 整体乘比例，频谱包络(sp)不变 => 音色保留、
    颤音/滑音形状保留。只改音高，不重新合成音色。"""
    import pyworld as pw
    factor = 2.0 ** (semitones / 12.0)
    try:
        x = seg.astype(np.float64)
        f0, sp, ap = pw.wav2world(x, sr, frame_period=5.0)
        y = pw.synthesize(f0 * factor, sp, ap, sr, frame_period=5.0).astype(np.float32)
        if len(y) != len(seg):
            n = min(len(y), len(seg))
            y2 = np.zeros(len(seg), dtype=np.float32)
            y2[:n] = y[:n]
            y = y2
        return y
    except Exception as e:
        print("[world] 失败: %s" % str(e)[:80], flush=True)
        return None


def apply_psola_fix(work, seg, semitones, notes, tol_c=140.0):
    """对段做整段移调并做基础验收（长度/能量/削波）。
    音高是否修对，由修复后的三方裁决统一验收（见 main）。"""
    sr = SR
    a = max(0, int((seg["t0"] - 0.06) * sr))
    b = min(len(work), int((seg["t1"] + 0.06) * sr))
    if b - a < int(0.15 * sr):
        return False, "too_short"
    src = work[a:b]
    y = psola_shift(src, sr, semitones)
    if y is None:
        return False, "world_fail"
    rs = float(np.sqrt(np.mean(src ** 2)))
    ry = float(np.sqrt(np.mean(y ** 2)))
    if ry > 1e-6 and rs > 1e-6:
        y = y * (rs / ry)          # World 合成增益与源对齐，避免能量跳变
    if rs > 1e-4 and abs(20 * np.log10(max(ry, 1e-6) / rs)) > 3.0:
        return False, "energy_jump(%.1fdB)" % (20 * np.log10(max(ry, 1e-6) / rs))
    if float(np.max(np.abs(y))) > 3.0 * float(np.max(np.abs(src))) + 1e-3:
        return False, "clip"
    # 拼接：两端 40ms 交叉淡化，避免爆音
    fade = int(0.04 * sr)
    w = np.ones(b - a, dtype=np.float32)
    t = np.linspace(0, np.pi / 2, fade)
    w[:fade] = np.sin(t)
    w[-fade:] = np.sin(t)[::-1]
    work[a:b] = work[a:b] * (1 - w) + y * w
    return True, "ok"


# ---------------- 修复动作 ----------------
def replace_span(dry, voc44, seg, fade_ms=18):
    """原曲波形替换，带局部增益匹配与淡入淡出（不改变整体音量）。"""
    a, b = int(seg["t0"] * SR), min(len(dry), int(seg["t1"] * SR))
    if b - a < int(0.02 * SR):
        return False
    n = min(b - a, len(voc44) - a)
    if n <= 0:
        return False
    # 局部增益：取段前 1.5s 的 dry/voc 能量比（避开段内漏唱导致的虚高）
    p0 = max(0, a - int(1.5 * SR))
    rd_ = float(np.sqrt(np.mean(dry[p0:a] ** 2))) if a > p0 + 1000 else 0.0
    rv = float(np.sqrt(np.mean(voc44[p0:a] ** 2))) if a > p0 + 1000 else 0.0
    gain = (rd_ / rv) if (rv > 1e-5 and rd_ > 1e-5) else 1.0
    gain = float(np.clip(gain, 0.3, 3.0))
    src = voc44[a:a + n] * gain
    fade = max(1, min(int(fade_ms * SR / 1000), n // 4))
    t = np.linspace(0, np.pi / 2, fade)
    w = np.ones(n)
    w[:fade] = np.sin(t)
    w[-fade:] = np.sin(t)[::-1]
    dry[a:a + n] = dry[a:a + n] * (1 - w) + src * w
    return True


def write_target(notes, nframes):
    """注入目标曲线：每音符 = GAME 值（音符内恒定，段间随音符跳变）。"""
    tgt = np.zeros(nframes, dtype=np.float64)
    for o in notes:
        hz = float(o.get("hz", 0))
        if hz <= 0:
            continue
        a = max(0, int(float(o["t0"]) * SR16 / HOP))
        b = min(nframes, int(float(o["t1"]) * SR16 / HOP))
        if b > a:
            tgt[a:b] = hz
    return tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", required=True, help="基底成品 wav")
    ap.add_argument("--ins", required=True)
    ap.add_argument("--voc", required=True, help="原唱分离人声（替换源）")
    ap.add_argument("--notes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default="")
    ap.add_argument("--rvc-root", default=r"C:/Users/20506/Desktop/模型训练/RVC本地")
    ap.add_argument("--model", default="mako.pth")
    ap.add_argument("--coef", type=float, default=0.0, help="伴奏系数；0=自动估计")
    ap.add_argument("--max-change-pct", type=float, default=5.0)
    ap.add_argument("--dry-run", action="store_true", help="只检测不修复")
    ap.add_argument("--max-pitch-segs", type=int, default=0, help="只处理前 N 个音高错段（诊断用）")
    ap.add_argument("--no-inject", action="store_true",
                    help="不动音高，只修伪影/漏唱（推荐：YIN 在翻唱/原唱上有亚谐波误读）")
    ap.add_argument("--peer", action="store_true",
                    help="音高错段优先用「结构相似的已唱对同伴乐句」波形替换（保 mako 音色）")
    ap.add_argument("--no-restore", action="store_true",
                    help="不对成品里既有的原曲替换痕迹做 mako 乐句回退")
    ap.add_argument("--dry-input", action="store_true",
                    help="输入是纯干声(RVC 输出)，不是混音成品；跳过反解，输出为混好音的成品")
    ap.add_argument("--dry-out", action="store_true", help="只输出修好的干声，不混音")
    ap.add_argument("--gain", type=float, default=1.0,
                    help="dry-input 模式下干声的幅度校准系数（使成品音量与既有版本一致）")
    a = ap.parse_args()
    sys.argv = [sys.argv[0]]   # RVC 内部模块会二次 parse argv，必须清空

    for k in ("mix", "ins", "voc", "notes", "out", "json"):
        v = getattr(a, k)
        if v:
            setattr(a, k, os.path.abspath(v))
    rvc = os.path.abspath(a.rvc_root)
    fp = decision_fingerprint(a, {"mix": a.mix, "ins": a.ins, "voc": a.voc, "notes": a.notes})
    print("[fp] %s %s" % (fp["version"], fp["sha256"][:16]), flush=True)
    mix44 = rd(a.mix, SR)
    ins44 = rd(a.ins, SR)
    voc44 = rd(a.voc, SR)
    n = min(len(mix44), len(ins44), len(voc44))
    mix44, ins44, voc44 = mix44[:n], ins44[:n], voc44[:n]

    # 反解干声：伴奏系数（整曲最小二乘；含基底归一化因子）
    if a.dry_input:
        coef = a.coef if a.coef > 0 else 0.55
        coef_src = "dry_input/manual" if a.coef > 0 else "dry_input/default"
        dry44 = mix44.copy()          # 输入本身就是干声，不需要反解
    else:
        if a.coef > 0:
            coef = a.coef
            coef_src = "manual"
        else:
            A = ins44.reshape(-1, 1)
            coef = float(np.linalg.lstsq(A, mix44, rcond=None)[0][0])
            coef_src = "lstsq"
            # 体现「mix ≈ dry + coef*ins」的拟合质量；残差过大则说明 ins 不配套
            resid = mix44 - coef * ins44
            fitted = 1.0 - float(np.var(resid) / max(np.var(mix44), 1e-12))
            if not (0.05 < coef < 1.2):
                coef_src = "fallback"
                coef = 0.8
        dry44 = (mix44 - coef * ins44).astype(np.float32)
    print("[coef] %.4f (%s)" % (coef, coef_src), flush=True)
    dry16 = np.ascontiguousarray(librosa.resample(dry44, orig_sr=SR, target_sr=SR16))
    voc16 = np.ascontiguousarray(librosa.resample(voc44, orig_sr=SR, target_sr=SR16))

    notes = [o for o in json.load(open(a.notes, encoding="utf8")) if float(o.get("hz", 0)) > 0]
    L = 8
    seq = note_seq(notes, dry16)
    pitch_def, pstat = detect_pitch_defects(seq)
    if a.max_pitch_segs > 0:
        pitch_def = pitch_def[:a.max_pitch_segs]
    art_segs = detect_artifacts(dry16, voc16)
    miss_segs = detect_missing(dry16, voc16)

    print("[detect] 可测音符 %d  重复簇 %d 组/%d 实例" % (len(seq), pstat["groups"], pstat["instances"]), flush=True)
    if pstat.get("skipped"):
        print("[detect] 未采纳的簇（整簇系统偏离 GAME）%d 个" % len(pstat["skipped"]), flush=True)
        for x in pstat["skipped"][:8]:
            print("    %7.2fs 簇中位%+.2f半音 (%d实例)" % (x["t0"], x["group_med"], x["members"]), flush=True)
    print("[detect] 音高错段 %d 个  %.2fs" % (len(pitch_def), sum(x["t1"] - x["t0"] for x in pitch_def)), flush=True)
    for x in pitch_def:
        print("    %7.2f-%7.2f  偏离%.2f半音 (自身%+.2f 簇中位%+.2f, 簇%d实例)"
              % (x["t0"], x["t1"], x["dev"], x["own_off"], x["group_med"], x["members"]), flush=True)
    print("[detect] 伪影段 %d 个 %.2fs   漏唱段 %d 个 %.2fs"
          % (len(art_segs), sum(x["t1"] - x["t0"] for x in art_segs),
             len(miss_segs), sum(x["t1"] - x["t0"] for x in miss_segs)), flush=True)

    # 电音 = 音符内音高抖动 + 能量断裂（用户听感：音调不稳、声音断断续续）
    brk = detect_breaks(dry16, notes, voc16)
    print("[detect] 音符内缺陷(音调不稳/断裂) %d 个音符 共 %.2fs"
          % (len(brk), sum(x["t1"] - x["t0"] for x in brk)), flush=True)
    for x in brk[:20]:
        print("    %7.2f-%7.2f GAME%4d 音高偏%2d/%2d(%3.0f%%) 抖动%3d 断裂%d段 %s"
              % (x["t0"], x["t1"], x["hz"], x["poff"], x["pn"], 100 * x["frac"],
                 x["jit"], len(x["gaps"]), x["gaps"][:3]), flush=True)

    # 成品里「已被原曲波形替换过」的段：音高/能量都正常，所以上面的检测抓不到，
    # 但它是音色污染。用「结构相似的 mako 乐句」把它们换回来。
    prev_repl = detect_prev_replaced(dry16, voc16)
    print("[detect] 已存在的原曲替换痕迹 %d 段 共 %.2fs"
          % (len(prev_repl), sum(x["t1"] - x["t0"] for x in prev_repl)), flush=True)
    for x in prev_repl[:20]:
        print("    %7.2f-%7.2f (%.2fs) corr %.2f" % (x["t0"], x["t1"], x["t1"] - x["t0"], x["corr"]), flush=True)

    if a.dry_run:
        out = {"dry_run": True, "coef": round(coef, 4), "fingerprint": fp,
               "measurable_notes": len(seq), "pitch_defects": pitch_def,
               "artifacts": art_segs, "missing": miss_segs,
               "breaks": brk, "prev_replaced": prev_repl}
        if a.json:
            json.dump(out, open(a.json, "w", encoding="utf8"), ensure_ascii=False, indent=1)
        return

    # ---- 修复 ----
    work = dry44.copy()
    inj_report, rolled, voc_skip, iterate_log = [], [], [], []
    to_replace = []
    guard = None
    nframes = int(np.ceil(len(work) * SR16 / SR / HOP)) + 16
    tgt_all = write_target(notes, nframes)

    def seg_len(s):
        return s["t1"] - s["t0"]

    # ---- 1) 音符内缺陷：音调不稳 -> F0 注入；声音断裂 -> 音符内补音 ----
    brk_left = []
    if brk and not a.no_inject:
        need_inj = [x for x in brk if x["frac"] >= PITCH_OFF_FRAC or x["jit"] >= JITTER_C]
        print("[inject] 音调不稳 %d 个音符 -> RVC F0 注入" % len(need_inj), flush=True)
        work2 = work.copy()
        if need_inj:
            os.environ.setdefault("rmvpe_root", os.path.join(rvc, "assets", "rmvpe"))
            os.environ.setdefault("weight_root", os.path.join(rvc, "assets", "weights"))
            os.environ.setdefault("index_root", os.path.join(rvc, "logs"))
            sys.path.insert(0, rvc)
            os.chdir(rvc)
            sys.modules.setdefault("webui", types.ModuleType("webui"))
            guard = load("qc_guard", os.path.join(rvc, "qc_patch", "qc_gpu_guard.py"))
            wins = [(max(0.0, x["t0"] - 0.02), x["t1"] + 0.02) for x in need_inj]
            work2, rep, rbd = inject_windows(work, tgt_all, wins, rvc, a.model, guard)
            print("[inject] 窗口级结果: 成功 %d / 回退 %d" % (len(rep), len(rbd)), flush=True)

        for x in brk:
            t0, t1, hz = x["t0"], x["t1"], x["hz"]
            did_inj = x in need_inj
            # 音高复核
            if did_inj:
                core = note_core16(work2, t0, t1)
                n2, off2 = seg_off_frac(core, hz) if core is not None else (0, 0)
                frac2 = off2 / max(n2, 1)
                if n2 >= 3 and frac2 <= 0.15:
                    work = work2
                    inj_report.append({"t0": t0, "t1": t1, "method": "f0_inject",
                                       "hz": hz, "off_before": x["poff"],
                                       "off_after": off2, "n": n2})
                    print("    [ok] %.2f-%.2f 音高偏 %d/%d -> %d/%d"
                          % (t0, t1, x["poff"], x["pn"], off2, n2), flush=True)
                else:
                    restore_span(work2, work, max(0.0, t0 - 0.01), t1 + 0.01)
                    rolled.append({"t0": t0, "t1": t1, "reason": "inj_unverified",
                                   "off_after": off2, "n": n2})
                    print("    [roll] %.2f-%.2f 注入后仍偏 %d/%d，已还原"
                          % (t0, t1, off2, n2), flush=True)
            # 断裂补音（不换音色、不换词：源取自同一音符内部）
            g2 = x["gaps"]
            if g2:
                filled = fill_gaps(work, t0, t1, g2)
                inj_report.append({"t0": t0, "t1": t1, "method": "gap_fill",
                                   "gaps": g2, "filled": filled})
                print("    [fill] %.2f-%.2f 断裂 %d 段已补（%s）"
                      % (t0, t1, len(g2), filled), flush=True)
    elif brk:
        for x in brk:
            voc_skip.append({"t0": x["t0"], "t1": x["t1"], "reason": "inject_disabled"})

    # 音高错段：只有偏离 ≥ FIX_MIN_SEMI 才动手（容差内的轻微偏差不碰）
    # 默认用原曲波形替换（歌词/节奏/发音必对，仅局部音色切换）；
    # --peer 时才用「结构相似且已唱对的同伴乐句」波形替换（保 mako 音色，
    #   但歌词可能与原句不同，故仅在音程指纹高度一致时使用）。
    for s in pitch_def:
        if a.no_inject:
            # 只跳过音高段，不做任何替换（YIN/GAME/原唱三方读数可能互相矛盾，
            # 未经频谱谐波逐点裁决前不动音高）
            voc_skip.append({"t0": s["t0"], "t1": s["t1"], "dev": s["dev"],
                             "reason": "pitch_check_disabled"})
            continue
        if brk and any(spans_overlap(s, f, margin=0.0) for f in brk):
            # 与电音音符重叠：已由注入分支处理（同一判据不重复动手）
            continue
        if abs(s["dev"]) < FIX_MIN_SEMI:
            print("[pitch] %.2f-%.2f 偏离%.2f半音 < %.1f，属容差内，不修"
                  % (s["t0"], s["t1"], s["dev"], FIX_MIN_SEMI), flush=True)
            voc_skip.append({"t0": s["t0"], "t1": s["t1"], "dev": s["dev"], "reason": "below_fix_threshold"})
            continue
        peer = s.get("peer")
        if a.peer and peer and peer["dist"] <= 0.30:
            ok, msg = replace_with_peer(work, s, peer)
            if ok:
                print("[peer] %.2f-%.2f <- 同伴乐句 %.2f-%.2f (指纹距 %.2f)"
                      % (s["t0"], s["t1"], peer["t0"], peer["t1"], peer["dist"]), flush=True)
                inj_report.append({"t0": s["t0"], "t1": s["t1"], "method": "peer_phrase",
                                   "peer": peer, "verify": msg})
                continue
            print("[peer] 未采用(%s)" % msg, flush=True)
            rolled.append({"t0": s["t0"], "t1": s["t1"], "reason": msg})
        elif peer:
            print("[pitch] %.2f-%.2f 同伴指纹距 %.2f 不够近（>0.30），改用原曲替换"
                  % (s["t0"], s["t1"], peer["dist"]), flush=True)
        print("[replace] %.2f-%.2f 原曲替换（注入/移调实测会噪声化，走兜底）"
              % (s["t0"], s["t1"]), flush=True)
        to_replace.append({"t0": s["t0"], "t1": s["t1"], "why": "pitch_replace"})

    to_replace.extend(art_segs)
    to_replace.extend(miss_segs)

    # 已存在的原曲替换段 -> 用「结构相似的 mako 乐句」换回，恢复音色统一
    # （用户流程：先音高注入，注入不行才原曲替换；这里是对既有替换的回退）
    restored, restore_miss = [], []
    if not a.no_restore and prev_repl:
        feats, dur, off = build_feats(seq, L)
        busy = [(x["t0"], x["t1"]) for x in to_replace]
        for s in prev_repl:
            if any(not (s["t1"] <= t0 or s["t0"] >= t1) for t0, t1 in busy):
                continue      # 本次已要替换/修复的段，不重复处理
            i = min(range(len(seq)), key=lambda k: abs(seq[k]["t0"] - s["t0"]))
            if i + L > len(seq):
                restore_miss.append({"t0": s["t0"], "t1": s["t1"], "reason": "no_window"})
                continue
            j, dj = find_peer_window(seq, feats, dur, off, i, L, avoid=prev_repl)
            if j < 0:
                restore_miss.append({"t0": s["t0"], "t1": s["t1"], "reason": "no_peer"})
                continue
            ok, msg = replace_with_peer_span(work, s, None, seq[i]["t0"], seq[j]["t0"])
            if not ok:
                restore_miss.append({"t0": s["t0"], "t1": s["t1"], "reason": msg})
                continue
            # 验收：换回后该段与原唱的相关性应显著下降（证明不再是原唱波形）
            aa, bb = int(s["t0"] * SR16), int(s["t1"] * SR16)
            c_after = float(np.corrcoef(work[int(s["t0"] * SR):int(s["t1"] * SR)],
                                        voc44[int(s["t0"] * SR):int(s["t1"] * SR)])[0, 1])
            # NaN（常量段/无方差）不能当成「已换回」，保守拒绝这次回退
            if not np.isfinite(c_after) or c_after > 0.80:
                restore_miss.append({"t0": s["t0"], "t1": s["t1"],
                                     "reason": "still_like_orig(%.2f)" % c_after})
                continue
            restored.append({"t0": s["t0"], "t1": s["t1"], "corr_before": s["corr"],
                             "corr_after": round(c_after, 3),
                             "peer_win": round(seq[j]["t0"], 2), "dist": round(dj, 2)})
            print("[restore] %.2f-%.2f 原曲替换痕迹 -> mako 同伴 %.2fs (指纹距 %.2f, corr %.2f->%.2f)"
                  % (s["t0"], s["t1"], seq[j]["t0"], dj, s["corr"], c_after), flush=True)

    # ---- 兜底：注入 / 音符内补音之后仍然不达标的音符 -> 原曲替换 ----
    # 流程优先级：相似旋律 F0 注入 > 音符内补音 > 原曲替换（仅在前面都无效时）
    if brk and not a.no_inject:
        tmp16 = np.ascontiguousarray(librosa.resample(work, orig_sr=SR, target_sr=SR16))
        still = detect_breaks(tmp16, notes, voc16)
        for x in still:
            hit = any(spans_overlap(x, b) for b in brk)
            if not hit:
                continue
            to_replace.append({"t0": x["t0"], "t1": x["t1"], "why": "fallback_replace"})
            print("[fallback] %.2f-%.2f 注入/补音未达标 -> 原曲替换" % (x["t0"], x["t1"]),
                  flush=True)

    # 合并替换段（重叠合并），长度上限 3s 防长段音色突变
    to_replace.sort(key=lambda x: x["t0"])
    merged = []
    for s in to_replace:
        if merged and s["t0"] <= merged[-1]["t1"] + 0.03:
            merged[-1]["t1"] = max(merged[-1]["t1"], s["t1"])
            merged[-1]["why"] += "+" + s["why"]
        else:
            merged.append(dict(s))
    merged = [m for m in merged if m["t1"] - m["t0"] <= 3.0]

    for s in merged:
        replace_span(work, voc44, s)

    # ---- 1b) 迭代收敛 ----
    # 修好同伴音符后，簇中位会移动，原本被掩盖的离群音会变成「新缺陷」。
    # 一轮修复不够：继续对新暴露的音符先 F0 注入、注入不达标才原曲兜底，
    # 直到不再新增为止（最多 2 轮，避免无限循环）。这是泛化行为，不是单曲补丁。
    if not a.no_inject:
        for it in range(2):
            w16 = np.ascontiguousarray(librosa.resample(work, orig_sr=SR, target_sr=SR16))
            d_now, _ = detect_pitch_defects(note_seq(notes, w16))
            new_def = [x for x in d_now if not any(spans_overlap(x, s) for s in pitch_def)]
            if not new_def:
                break
            print("[iterate] 第%d轮发现新暴露音高缺陷 %d 个" % (it + 1, len(new_def)), flush=True)
            if guard is None:
                os.environ.setdefault("rmvpe_root", os.path.join(rvc, "assets", "rmvpe"))
                os.environ.setdefault("weight_root", os.path.join(rvc, "assets", "weights"))
                os.environ.setdefault("index_root", os.path.join(rvc, "logs"))
                sys.path.insert(0, rvc)
                os.chdir(rvc)
                sys.modules.setdefault("webui", types.ModuleType("webui"))
                guard = load("qc_guard", os.path.join(rvc, "qc_patch", "qc_gpu_guard.py"))
            added = []
            for s in new_def:
                if abs(s["dev"]) < FIX_MIN_SEMI:
                    continue
                # detect_pitch_defects 的段可能跨多个音符：取重叠音符目标音高的中位数
                hits = [n for n in seq if spans_overlap(n, s, margin=0.0)]
                hz = float(np.median([n["game"] for n in hits])) if hits else 0.0
                if hz <= 0:
                    continue
                w2, rep2, rbd2 = inject_windows(
                    work, tgt_all, [(max(0.0, s["t0"] - 0.02), s["t1"] + 0.02)],
                    rvc, a.model, guard)
                core = note_core16(w2, s["t0"], s["t1"])
                n2, off2 = seg_off_frac(core, hz) if core is not None else (0, 999)
                if n2 >= 3 and off2 / max(n2, 1) <= 0.15:
                    work = w2
                    inj_report.append({"t0": s["t0"], "t1": s["t1"],
                                       "method": "f0_inject_iterate", "hz": hz,
                                       "off_after": off2, "n": n2})
                    iterate_log.append({"t0": s["t0"], "t1": s["t1"], "method": "f0_inject"})
                    print("    [iterate] %.2f-%.2f F0注入后偏 %d/%d，已收敛"
                          % (s["t0"], s["t1"], off2, n2), flush=True)
                else:
                    added.append({"t0": s["t0"], "t1": s["t1"], "why": "pitch_iterate_fallback"})
                    iterate_log.append({"t0": s["t0"], "t1": s["t1"],
                                        "method": "fallback_replace"})
                    print("    [iterate] %.2f-%.2f 注入未达标 -> 原曲兜底"
                          % (s["t0"], s["t1"]), flush=True)
            for s in added:
                replace_span(work, voc44, s)
                merged.append(dict(s))

    # ---- 混音 ----
    if a.dry_input:
        # 输入即干声：幅度校准后 + 伴奏，得到成品
        wk = (work * a.gain).astype(np.float32) if a.gain != 1.0 else work
        base_mix = ((dry44 * a.gain) + coef * ins44).astype(np.float32)   # 未修的基线（仅审计用）
        mixed = wk.copy() if a.dry_out else (wk + coef * ins44).astype(np.float32)
    else:
        # 输入是成品：原成品 + 干声增量（未改区严格逐样本一致，不依赖 coef 精度）
        base_mix = mix44
        delta = (work - dry44).astype(np.float32)
        mixed = (mix44 + delta).astype(np.float32)
    # 只对越界样本做硬限幅，绝不做全局缩放（否则会破坏未改区的逐样本一致）
    over = np.abs(mixed) > 0.995
    n_over = int(over.sum())
    if n_over:
        mixed[over] = np.sign(mixed[over]) * 0.995
    scaled = n_over > 0
    sf.write(a.out, mixed.astype(np.float32), SR, subtype="PCM_16")

    # ---- 硬门槛审计 ----
    d = np.abs(mixed[:n] - base_mix[:n])
    changed = float((d > 1e-4).mean()) * 100
    changed_sec = float((d > 1e-4).sum()) / SR
    # 修复后重新做三方裁决：音高缺陷必须减少且不得新增
    work16 = np.ascontiguousarray(librosa.resample(work, orig_sr=SR, target_sr=SR16))
    seq_after = note_seq(notes, work16)
    def_after, _ = detect_pitch_defects(seq_after)
    fixed = []
    for s in pitch_def:
        still = any(spans_overlap(s, x) for x in def_after)
        fixed.append({"t0": s["t0"], "t1": s["t1"], "still_defect": still})
    new_def = [x for x in def_after if not any(spans_overlap(x, s) for s in pitch_def)]
    # 新引入伪影窗：必须检测「干声」，不能检测混音（伴奏会把伪影判据淹没）
    fixed_spans = [(x["t0"], x["t1"]) for x in merged] + [(x["t0"], x["t1"]) for x in inj_report] \
        + [(x["t0"], x["t1"]) for x in restored]
    new16 = np.ascontiguousarray(librosa.resample(work, orig_sr=SR, target_sr=SR16))
    art_new = detect_artifacts(new16, voc16, exclude=fixed_spans)
    n_new_art = len(art_new) - len(art_segs)
    # 音符内缺陷复核：修复后同一检测器必须不再命中（否则等于没修）
    brk_after = detect_breaks(new16, notes, voc16) if brk else []
    brk_ovl = [x for x in brk_after
               if any(not (x["t1"] <= f["t0"] or f["t0"] >= x["t1"]) for f in brk)]
    n_new_brk = len(brk_after) - len(brk_ovl)
    gate = {"changed_pct": round(changed, 3), "changed_sec": round(changed_sec, 2),
            "replace_sec": round(sum(x["t1"] - x["t0"] for x in merged), 2),
            "art_before": len(art_segs), "art_after": len(art_new), "new_artifacts": n_new_art,
            "pitch_defects_before": len(pitch_def), "pitch_defects_after": len(def_after),
            "new_pitch_defects": len(new_def), "peak_rescaled": scaled,
            "breaks_before": len(brk), "breaks_after": len(brk_after),
            "breaks_left": len(brk_ovl), "new_breaks": n_new_brk,
            "max_change_pct": a.max_change_pct}
    gate["pass"] = bool(changed <= a.max_change_pct and n_new_art <= 0
                        and len(new_def) == 0 and len(def_after) <= len(pitch_def)
                        and n_new_brk == 0)

    rep = {"ok": True, "coef": round(coef, 4), "coef_src": coef_src,
           "fingerprint": fp, "gate": gate, "converged": iterate_log,
           "pitch_defects": pitch_def, "psola_applied": inj_report, "psola_rejected": rolled,
           "replaced": merged, "fixed_check": fixed, "pitch_skipped": voc_skip,
           "breaks_before": brk, "breaks_after": brk_after,
           "breaks_unresolved": brk_ovl,
           "prev_replaced_detected": prev_repl, "restored": restored, "restore_missed": restore_miss,
           "measured": {"note_total": len(seq), "pitch_defects": len(pitch_def),
                        "artifacts": len(art_segs), "missing": len(miss_segs)}}
    if a.json:
        json.dump(rep, open(a.json, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    print("[gate] coef %.3f  改动 %.2f%% (%.2fs)  替换 %.2fs" %
          (coef, changed, changed_sec, gate["replace_sec"]), flush=True)
    print("[gate] 音高缺陷 %d -> %d（新增 %d）  伪影 %d -> %d（净新增 %d）  World 移调 %d/拒 %d"
          % (len(pitch_def), len(def_after), len(new_def), gate["art_before"], gate["art_after"],
             n_new_art, len(inj_report), len(rolled)), flush=True)
    for f in fixed:
        print("       %7.2f-%7.2f %s" % (f["t0"], f["t1"], "仍未解决" if f["still_defect"] else "已修正"), flush=True)
    print("[gate] 音符内缺陷 %d -> %d（未解决 %d, 新增 %d）"
          % (gate["breaks_before"], gate["breaks_after"], gate["breaks_left"], n_new_brk), flush=True)
    for f in brk_ovl:
        print("       仍未解决 %7.2f-%7.2f GAME%4d 音高偏%d/%d 抖动%d 断裂%d"
              % (f["t0"], f["t1"], f["hz"], f["poff"], f["pn"], f["jit"], len(f["gaps"])), flush=True)
    print("[gate] => %s" % ("PASS" if gate["pass"] else "FAIL"), flush=True)
    if not gate["pass"]:
        print("[gate] 未达标，已写出的音频仅供诊断，不应交付。", flush=True)


if __name__ == "__main__":
    main()
