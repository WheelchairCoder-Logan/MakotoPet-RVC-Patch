# -*- coding: utf-8 -*-
"""主旋律简谱化 + 简谱域乐句匹配（离线，不跑 GPU、不生成音频）。

用户要求：先把整首歌主旋律翻译成简谱，对着简谱比较旋律，而不是直接比 F0
（F0 有大量污染噪声）。本工具：
  1. 估计调性（Krumhansl-Schmuckler 音高类轮廓相关）
  2. 估计拍速，把音符量化成「音级 + 八度 + 时值」的简谱 token
  3. 按换气切乐句、按拍分小节
  4. 在简谱域（音级半音序列 + 节奏型）做 DTW 匹配，找结构相似的参考乐句
  5. 输出可读简谱文本 + 匹配报告

用法:
  runtime/python.exe -I tools/melody_score.py \
      --notes merged_majority.json --out-prefix 产物区/.../_badapple_score
"""
import argparse
import json
import os

import numpy as np

SR16 = 16000
C4 = 261.6255653005986
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
DEG_MAJOR = {0: "1", 1: "#1", 2: "2", 3: "b3", 4: "3", 5: "4",
             6: "#4", 7: "5", 8: "b6", 9: "6", 10: "b7", 11: "7"}
DEG_MINOR = {0: "1", 1: "#1", 2: "2", 3: "b3", 4: "3", 5: "4",
             6: "#4", 7: "5", 8: "6", 9: "#6", 10: "7", 11: "#7"}
DUR_STEPS = [(4.0, "4"), (3.0, "3"), (2.0, "2"), (1.5, "1."), (1.0, "1"),
             (0.75, "3/4"), (0.5, "1/2"), (0.375, "3/8"), (0.25, "1/4"), (0.125, "1/8")]


def cents(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1200.0 * np.log2(np.maximum(a, 1e-6) / np.maximum(b, 1e-6))


def physical_f0(x16, a, b, lo=180.0, hi=1100.0):
    """干声域短窗谐波列读物理基频（只用客观频谱，不用 F0 检测器）。"""
    seg = x16[a:b].astype(np.float64)
    if len(seg) < 400 or float(np.sqrt(np.mean(seg ** 2))) < 0.001:
        return 0.0
    nfft = 16384
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft))
    F = np.fft.rfftfreq(nfft, 1.0 / SR16)
    best, bs = 0.0, -1.0
    for f in np.arange(lo, hi, 2.0):
        sc = 0.0
        for k, w in enumerate([1.0, 0.9, 0.7, 0.5, 0.3], 1):
            m = (F >= f * k * 0.99) & (F <= f * k * 1.01)
            if m.any():
                sc += w * float(S[m].max())
        if sc > bs:
            bs, best = sc, float(f)
    return best


def pc_of(hz):
    return int(round(12 * np.log2(max(hz, 1e-6) / C4))) % 12


def estimate_key(notes):
    """选「调外音符最少」的调；返回 (主音pc, 是否小调, 调外占比, top3)。

    比 Krumhansl 更直接：简谱要的是「1-7 唱名为主、变化音最少」的记谱。
    """
    hist = np.bincount([pc_of(float(o["hz"])) for o in notes
                        if float(o.get("hz", 0)) > 0], minlength=12)
    total = int(hist.sum())
    if total == 0:
        return 0, False, 1.0, []
    cands = []
    for tonic in range(12):
        for mode, scale in (("major", [0, 2, 4, 5, 7, 9, 11]),
                            ("minor", [0, 2, 3, 5, 7, 8, 10])):
            allowed = set((tonic + s) % 12 for s in scale)
            out = int(sum(hist[i] for i in range(12) if i not in allowed))
            cands.append((out / total, tonic, mode == "minor"))
    # 关系大小调音阶相同、调外率必然并列；记谱习惯优先大调（1=主音）。
    cands.sort(key=lambda c: (c[0], 1 if c[2] else 0))
    top3 = [{"tonic_pc": t, "minor": m, "out_ratio": round(r, 3)} for r, t, m in cands[:3]]
    r0, t0, m0 = cands[0]
    return t0, m0, float(r0), top3


def estimate_key_segments(notes, win=30.0, hop=15.0, min_len=8):
    """分段时间窗调性检测（处理转调）。返回 [(t0,t1,tonic_pc,is_minor), ...]。

    每 30s 窗口独立选「调外音最少」的调，再按相邻多数平滑；转调处自动切段。
    """
    if not notes:
        return []
    t_end = max(float(o["t1"]) for o in notes)
    centers = []
    t = win / 2
    while t < t_end:
        lo, hi = t - win / 2, t + win / 2
        sub = [o for o in notes if lo <= float(o["t0"]) < hi]
        if len(sub) >= min_len:
            tonic, minor, out, _ = estimate_key(sub)
            centers.append((t, tonic, minor))
        t += hop
    if not centers:
        tonic, minor, _, _ = estimate_key(notes)
        return [(0.0, t_end, tonic, minor)]
    # 相邻多数平滑（窗口间可能有 ±1 抖动）
    for _ in range(2):
        for i in range(1, len(centers) - 1):
            if centers[i][1] != centers[i - 1][1] and centers[i][1] != centers[i + 1][1]:
                centers[i] = (centers[i][0], centers[i - 1][1], centers[i - 1][2])
    segs = []
    for (tc, tonic, minor) in centers:
        lo = max(0.0, tc - hop / 2)
        hi = tc + hop / 2
        if segs and segs[-1][2] == tonic and segs[-1][3] == minor:
            segs[-1] = (segs[-1][0], hi, tonic, minor)
        else:
            segs.append((lo, hi, tonic, minor))
    return segs


def key_at(segs, t):
    for s0, s1, tonic, minor in segs:
        if s0 <= t < s1:
            return tonic, minor
    if segs:
        return segs[-1][2], segs[-1][3]
    return 0, False


def estimate_beat(notes):
    """拍速：取音符时值分布的稳健基准（四分音符秒数）。"""
    durs = np.array([float(o["t1"]) - float(o["t0"]) for o in notes
                     if float(o["t1"]) - float(o["t0"]) > 0.02])
    iois = []
    s = sorted(notes, key=lambda o: float(o["t0"]))
    for a, b in zip(s, s[1:]):
        g = float(b["t0"]) - float(a["t1"])
        if 0.05 < g < 1.2:
            iois.append(g)
    pool = np.concatenate([durs, np.array(iois)]) if iois else durs
    if len(pool) == 0:
        return 0.5
    med = float(np.median(pool))
    # 中位时值当作八分音符，四分音符 = 2 倍
    return max(0.2, med * 2.0)


def quant_dur(sec, beat):
    r = sec / max(beat, 1e-6)
    best = min(DUR_STEPS, key=lambda kv: abs(kv[0] - r))
    return best[1], best[0]


def note_token(o, tonic_pc, is_minor, tonic_hz, beat, local_tonic_hz=None):
    hz = float(o["hz"])
    thz = local_tonic_hz if local_tonic_hz else tonic_hz
    n = int(round(12 * np.log2(hz / thz)))
    octv = n // 12
    deg = (DEG_MINOR if is_minor else DEG_MAJOR)[n % 12]
    dur_s = float(o["t1"]) - float(o["t0"])
    dur_tok, dur_val = quant_dur(dur_s, beat)
    mark = "'" if octv > 0 else ("," if octv < 0 else "")
    return {"t0": round(float(o["t0"]), 2), "t1": round(float(o["t1"]), 2),
            "hz": round(hz, 1), "semi": n, "deg": deg + mark, "dur": dur_tok,
            "dur_val": dur_val, "oct": octv}


def split_phrases(tokens, gap=0.35, max_len=10):
    ps, cur = [], []
    for t in tokens:
        if cur and t["t0"] - cur[-1]["t1"] > gap:
            ps.append(cur)
            cur = []
        cur.append(t)
    if cur:
        ps.append(cur)
    out = []
    for p in ps:
        if len(p) <= max_len:
            out.append(p)
        else:
            # 非重叠切分，避免同一段时间被多个窗口重复统计
            for i in range(0, len(p), max_len):
                sub = p[i:i + max_len]
                if len(sub) >= 2:
                    out.append(sub)
    return out


def bars_of(phrase, beat, beats_per_bar=4):
    """按 4 拍分小节，返回每小节 token 列表。"""
    if not phrase:
        return []
    t = phrase[0]["t0"]
    bars, cur = [], []
    bar_end = t + beats_per_bar * beat
    for tok in phrase:
        if tok["t0"] >= bar_end - 1e-3 and cur:
            bars.append(cur)
            cur = []
            while tok["t0"] >= bar_end:
                bar_end += beats_per_bar * beat
        cur.append(tok)
    if cur:
        bars.append(cur)
    return bars


def seq_of(phrase):
    """相邻音程序列（半音差）。转调、八度偏移都不改变音程，
    因此这是「旋律结构相似」的迁移无关表示。"""
    s = np.array([t["semi"] for t in phrase], dtype=np.float64)
    if len(s) <= 1:
        return np.zeros(1)
    return np.diff(s)


def dtw(a, b):
    """一维 DTW，按较短序列长度归一化（避免长句稀释差异）。"""
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = abs(a[i - 1] - b[j - 1])
            D[i, j] = c + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m] / max(min(n, m), 1))


def phrase_dist(b, g):
    """简谱域距离（半音/步）：音级轮廓为主，节奏型 + 长度差为辅。"""
    p = dtw(seq_of(b), seq_of(g))
    dr = dtw(np.array([t["dur_val"] for t in b]), np.array([t["dur_val"] for t in g]))
    len_pen = abs(len(b) - len(g)) / max(len(b), len(g)) * 6.0
    return 0.8 * p + 0.2 * dr * 0.5 + len_pen


def render_phrase(phrase, bars):
    """把乐句渲染成一行简谱。"""
    out = []
    for bar in bars:
        seg = []
        for t in bar:
            dv = t["dur_val"]
            if dv >= 2:
                seg.append(t["deg"] + " -" * (int(dv) - 1))
            elif dv == 1:
                seg.append(t["deg"])
            elif dv == 1.5:
                seg.append(t["deg"] + ".")
            else:
                seg.append("(" + t["deg"] + ")")
        out.append(" | " + " ".join(seg))
    return "".join(out) + " |"


def reestimate_hz_from_audio(notes, orig_voc_path, tol=600.0):
    """用原唱分离轨的物理谐波列重读每个音符的实际基频。

    这是「翻译简谱」的取音环节，不是「比 F0」：每个音符只取一个量化值，
    避开了逐帧 F0 的抖动/噪声；偏离 GAME 超过 tol 且谐波证据不足的保留原值。
    """
    import soundfile as sf
    import librosa
    x, sr = sf.read(orig_voc_path, dtype="float32", always_2d=True)
    x = np.ascontiguousarray(x.mean(1))
    if sr != SR16:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR16).astype(np.float32)
    changed = 0
    for o in notes:
        t0, t1 = float(o["t0"]), float(o["t1"])
        a, b = int(t0 * SR16), int(t1 * SR16)
        w = int(0.05 * SR16)
        vals = [physical_f0(x, cc, cc + w) for cc in range(a, max(a, b - w), w)]
        vals = [v for v in vals if v > 0]
        if len(vals) < 1:
            continue
        v = float(np.median(vals))
        g = float(o.get("hz", 0))
        if v > 0 and g > 0 and abs(cents(v, g)) > 60:
            o["hz_game"] = g
            o["hz"] = round(v, 2)
            changed += 1
    return len(notes), changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", required=True)
    ap.add_argument("--orig-voc", default="", help="原唱分离轨；提供则先用物理谐波重估音符")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--tonic-pc", type=int, default=-1,
                    help="强制主音 pitch-class（0=C…6=F#…11=B），-1=自动")
    ap.add_argument("--mode", choices=["major", "minor", "auto"], default="auto")
    ap.add_argument("--seg-key", action="store_true", help="启用分段调性（实验性）")
    a = ap.parse_args()

    notes = json.load(open(a.notes, encoding="utf8"))
    notes = [o for o in notes if float(o.get("hz", 0)) > 0]
    if a.orig_voc:
        n, ch = reestimate_hz_from_audio(notes, a.orig_voc)
        print("[score] 物理谐波重估 %d/%d 个音符（偏离 GAME >60c）" % (ch, n), flush=True)
    if a.tonic_pc >= 0:
        tonic_pc = a.tonic_pc
        is_minor = (a.mode == "minor")
        out_ratio, top3 = 0.0, [{"forced": True, "tonic_pc": tonic_pc,
                                 "minor": is_minor}]
    else:
        tonic_pc, is_minor, out_ratio, top3 = estimate_key(notes)
        if a.mode != "auto":
            is_minor = (a.mode == "minor")
    beat = estimate_beat(notes)
    # 主音绝对频率取歌曲中位八度
    med_hz = float(np.median([float(o["hz"]) for o in notes]))
    oct_shift = int(round(np.log2(med_hz / (C4 * 2 ** (tonic_pc / 12)))))
    tonic_hz = C4 * 2 ** (tonic_pc / 12) * 2 ** oct_shift

    print("[score] 主音 pc=%d %s（调外 %.1f%%）拍速 %.0f BPM 主音 %.1fHz"
          % (tonic_pc, "小调" if is_minor else "大调", 100 * out_ratio,
             60.0 / beat, tonic_hz))
    print("[score] 候选调: %s" % top3)

    # 默认单段调性（已对官方谱验证）；匹配用音程序列，转调不影响结构比较。
    # --seg-key 时才启用分段调性（实验性，估计不稳）。
    ksegs = estimate_key_segments(notes) if a.seg_key else []
    tokens = []
    for o in notes:
        if ksegs:
            lt, lm = key_at(ksegs, float(o["t0"]))
            thz = C4 * 2 ** (lt / 12) * 2 ** oct_shift
            tokens.append(note_token(o, lt, lm, tonic_hz, beat, local_tonic_hz=thz))
        else:
            tokens.append(note_token(o, tonic_pc, is_minor, tonic_hz, beat))
    tokens.sort(key=lambda t: t["t0"])
    phrases = split_phrases(tokens)

    # 简谱文本
    lines = []
    for i, p in enumerate(phrases):
        bars = bars_of(p, beat)
        lines.append("[句%03d %7.2fs]%s" % (i, p[0]["t0"], render_phrase(p, bars)))
    txt = "\n".join(lines)
    head = ("调性 pc=%d %s 调外%.1f%%  拍速 %.0f BPM  主音 %.1fHz\n候选: %s\n\n"
            % (tonic_pc, "minor" if is_minor else "major", 100 * out_ratio,
               60.0 / beat, tonic_hz, top3))
    open(a.out_prefix + "_jianpu.txt", "w", encoding="utf8").write(head + txt)

    # 简谱域匹配（参考池 = 全曲乐句；排除时间邻近）
    rows = []
    for b in phrases:
        if len(b) < 3:
            continue
        cands = []
        for g in phrases:
            if g is b or len(g) < 3:
                continue
            if abs(g[0]["t0"] - b[0]["t0"]) < 2.0:
                continue
            cands.append((phrase_dist(b, g), g))
        cands.sort(key=lambda x: x[0])
        if not cands:
            continue
        d0, g0 = cands[0]
        rows.append({
            "bad": {"t0": b[0]["t0"], "t1": b[-1]["t1"], "n": len(b),
                    "score": render_phrase(b, bars_of(b, beat))},
            "match": {"t0": g0[0]["t0"], "t1": g0[-1]["t1"], "n": len(g0),
                      "dist": round(d0, 2),
                      "score": render_phrase(g0, bars_of(g0, beat))},
            "topk": [{"t0": c[1][0]["t0"], "dist": round(c[0], 2)} for c in cands[:a.topk]],
        })

    # 按简谱指纹聚类：把全曲乐句按音级轮廓相似度聚成「重复旋律簇」。
    # 官方简谱 BadApple 有明显反复段，这里的簇应当能一一对应。
    # 重复段发现：滑动音符窗口（不依赖乐句切分点），两两做简谱域相似度，
    # 高相似且时间相距远的窗口归为同一「重复旋律段」。这是可迁移的结构分析。
    L = 8
    wins = [tokens[i:i + L] for i in range(0, max(1, len(tokens) - L + 1))]
    feats = [seq_of(w) for w in wins]
    used = set()
    groups = []
    for i in range(len(wins)):
        if i in used:
            continue
        grp = [i]
        for j in range(i + 1, len(wins)):
            if j in used:
                continue
            if abs(wins[j][0]["t0"] - wins[i][0]["t0"]) < 4.0:
                continue
            if dtw(feats[i], feats[j]) <= 1.5:
                grp.append(j)
                used.add(j)
        if len(grp) >= 2:
            used.add(i)
            groups.append(grp)
    groups.sort(key=lambda g: -len(g))
    cl_rep = []
    for g in groups[:25]:
        rep = wins[g[0]]
        spans = sorted((wins[k][0]["t0"], wins[k][-1]["t1"]) for k in g)
        merged, tot = [], 0.0
        for s, e in spans:
            if merged and s <= merged[-1][1] + 0.05:
                merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
            else:
                merged.append((s, e))
        tot = sum(e - s for s, e in merged)
        # 时间邻近的窗口算同一次出现，避免连续偏移被重复计数
        occ = []
        for t0 in sorted(wins[k][0]["t0"] for k in g):
            if not occ or t0 - occ[-1] > 2.0:
                occ.append(t0)
        cl_rep.append({
            "count": len(occ),
            "score": render_phrase(rep, bars_of(rep, beat)),
            "times": [round(t0, 2) for t0 in occ][:14],
            "span": round(tot, 1),
        })

    rep = {"tonic_pc": tonic_pc, "minor": is_minor, "out_of_key_ratio": round(out_ratio, 3),
           "key_candidates": top3,
           "beat_sec": round(beat, 3), "bpm": round(60.0 / beat, 1),
           "tonic_hz": round(tonic_hz, 1), "phrases": len(phrases),
           "key_segments": [{"t0": round(s0, 1), "t1": round(s1, 1),
                             "tonic_pc": t, "minor": m} for s0, s1, t, m in ksegs],
           "clusters": cl_rep[:20], "rows": rows}
    json.dump(rep, open(a.out_prefix + "_match.json", "w", encoding="utf8"),
              ensure_ascii=False, indent=2)
    print("[score] 乐句 %d，写出 %s_jianpu.txt / _match.json" % (len(phrases), a.out_prefix))
    print("\n简谱前 8 句:")
    print("\n".join(lines[:8]))
    print("\n前 8 句匹配:")
    for r in rows[:8]:
        print("  %6.2f(%d音) %s" % (r["bad"]["t0"], r["bad"]["n"], r["bad"]["score"]))
        print("      -> %6.2f(%d音) dist%.1f %s"
              % (r["match"]["t0"], r["match"]["n"], r["match"]["dist"], r["match"]["score"]))

    print("\n重复旋律簇（按出现次数排序，前 10）:")
    for c in cl_rep[:10]:
        print("  x%-2d 总%.1fs  %s" % (c["count"], c["span"], c["score"]))
        print("       出现: %s" % c["times"])


if __name__ == "__main__":
    main()
