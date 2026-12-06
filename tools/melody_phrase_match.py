# -*- coding: utf-8 -*-
"""乐句级旋律检索（离线，只读，不跑 GPU、不生成音频）。

与 goldflow 的逐音符 F0 借用不同：
  1. 先把 GAME 音符序列切成「乐句/小节」（按换气间隔 + 最大长度）
  2. 只把「整句每个音符都验证唱对」的乐句放进参考池
  3. 对唱错的乐句，用「相对音高轮廓 + 节奏比」做 DTW 匹配，
     在全曲找结构最相似的参考乐句
  4. 输出匹配报告，供人工确认匹配是否合理

用法:
  runtime/python.exe -I tools/melody_phrase_match.py \
      --cover 翻唱干声.wav --orig-voc 原唱分离.wav \
      --notes merged_majority.json --out phrase_match.json
"""
import argparse
import json
import os
import sys

import numpy as np

SR16 = 16000
GAP = 0.35          # 乐句切分：相邻音符间隔超过此值视为换气断开
MAX_PHRASE = 8      # 单句最多音符数，超出则滑窗切


def load(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cents(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1200.0 * np.log2(np.maximum(a, 1e-6) / np.maximum(b, 1e-6))


def read16(path):
    import soundfile as sf
    import librosa
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = np.ascontiguousarray(x.mean(1))
    if sr != SR16:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR16).astype(np.float32)
    return x


def physical_f0(x16, a, b, lo=180.0, hi=1100.0):
    """短窗谐波列读物理基频（干声域，不依赖任何 F0 检测器）。"""
    seg = x16[a:b].astype(np.float64)
    if len(seg) < 400:
        return 0.0
    if float(np.sqrt(np.mean(seg ** 2))) < 0.001:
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


def note_hz_mean(x16, t0, t1, W=0.05):
    a, b = int(t0 * SR16), int(t1 * SR16)
    w = int(W * SR16)
    vals = [physical_f0(x16, cc, cc + w) for cc in range(a, max(a, b - w), w)]
    vals = [v for v in vals if v > 0]
    return float(np.median(vals)) if vals else 0.0


def split_phrases(notes, gap=GAP, max_len=MAX_PHRASE):
    """按换气间隔切乐句，超长再滑窗切开。返回 [[note,...], ...]。"""
    notes = sorted([o for o in notes if float(o.get("hz", 0)) > 0],
                   key=lambda o: float(o["t0"]))
    phrases, cur = [], []
    for o in notes:
        if cur and float(o["t0"]) - float(cur[-1]["t1"]) > gap:
            phrases.append(cur)
            cur = []
        cur.append(o)
    if cur:
        phrases.append(cur)
    out = []
    for p in phrases:
        if len(p) <= max_len:
            out.append(p)
        else:
            for i in range(0, len(p), max_len // 2 or 1):
                sub = p[i:i + max_len]
                if len(sub) >= 2:
                    out.append(sub)
    return out


def phrase_contour(phrase, seq_hz):
    """相对音高轮廓（cents，以句内中位为 0）+ 节奏比。"""
    pitches = np.array([float(o["hz"]) for o in phrase], dtype=np.float64)
    if len(pitches) == 0:
        return None
    rel = np.array([cents(p, float(np.median(pitches))) for p in pitches])
    durs = np.array([float(o["t1"]) - float(o["t0"]) for o in phrase], dtype=np.float64)
    durs = durs / max(durs.mean(), 1e-6)
    return {"rel": rel, "dur": durs, "t0": float(phrase[0]["t0"]),
            "t1": float(phrase[-1]["t1"]), "n": len(phrase),
            "med_hz": float(np.median(pitches))}


def dtw(a, b):
    """一维序列 DTW，返回平均每步代价（cents）。"""
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = abs(a[i - 1] - b[j - 1])
            D[i, j] = c + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m] / max(n + m, 1))


def phrase_verified(x16, orig16, phrase, tol=150.0):
    """整句验证：每个音符的翻唱物理 F0 与原唱物理 F0 都贴 GAME。"""
    ok = 0
    for o in phrase:
        g = float(o.get("hz", 0))
        t0, t1 = float(o["t0"]), float(o["t1"])
        cv = note_hz_mean(x16, t0, t1)
        ov = note_hz_mean(orig16, t0, t1)
        if cv <= 0 or ov <= 0:
            continue
        if abs(cents(cv, g)) < tol and abs(cents(ov, g)) < tol:
            ok += 1
    return ok == len(phrase) and len(phrase) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cover", required=True)
    ap.add_argument("--orig-voc", required=True)
    ap.add_argument("--notes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", type=int, default=3)
    a = ap.parse_args()

    cover = read16(a.cover)
    orig = read16(a.orig_voc)
    notes = json.load(open(a.notes, encoding="utf8"))
    phrases = split_phrases(notes)
    print("[phrase] 切出乐句 %d 句，音符 %d" % (len(phrases), len(notes)), flush=True)

    feats = []
    for p in phrases:
        f = phrase_contour(p, None)
        if f is None:
            continue
        f["verified"] = phrase_verified(cover, orig, p)
        feats.append(f)

    good = [f for f in feats if f["verified"]]
    bad = [f for f in feats if not f["verified"]]
    print("[phrase] 验证唱对(入参考池) %d 句 / 唱错 %d 句" % (len(good), len(bad)), flush=True)

    rows = []
    for b in bad:
        cands = []
        for g in good:
            if abs(g["t0"] - b["t0"]) < 0.5:
                continue
            d = 0.6 * dtw(b["rel"], g["rel"]) + 0.4 * dtw(b["dur"], g["dur"]) * 40.0
            cands.append((d, g))
        cands.sort(key=lambda x: x[0])
        best = cands[0] if cands else None
        rows.append({
            "bad": {"t0": round(b["t0"], 2), "t1": round(b["t1"], 2), "n": b["n"],
                    "med_hz": round(b["med_hz"], 1),
                    "rel": [round(float(x), 0) for x in b["rel"]]},
            "match": ({"t0": round(best[1]["t0"], 2), "t1": round(best[1]["t1"], 2),
                       "n": best[1]["n"], "med_hz": round(best[1]["med_hz"], 1),
                       "dist": round(best[0], 1),
                       "rel": [round(float(x), 0) for x in best[1]["rel"]]}
                      if best else None),
            "topk": [{"t0": round(c[1]["t0"], 2), "dist": round(c[0], 1)}
                     for c in cands[:a.topk]],
        })

    dists = [r["match"]["dist"] for r in rows if r["match"]]
    rep = {
        "phrases": len(phrases), "good": len(good), "bad": len(bad),
        "matched": len(dists),
        "dist_median": round(float(np.median(dists)), 1) if dists else None,
        "dist_p90": round(float(np.percentile(dists, 90)), 1) if dists else None,
        "rows": rows[:60],
    }
    json.dump(rep, open(a.out, "w", encoding="utf8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"},
                     ensure_ascii=False, indent=1))
    print("\n前 12 个错句匹配:")
    for r in rows[:12]:
        m = r["match"]
        if m:
            print("  错 %6.2f-%6.2f(%d音 %4.0fHz) -> 参考 %6.2f-%6.2f(%d音 %4.0fHz) dist %.0f"
                  % (r["bad"]["t0"], r["bad"]["t1"], r["bad"]["n"], r["bad"]["med_hz"],
                     m["t0"], m["t1"], m["n"], m["med_hz"], m["dist"]))


if __name__ == "__main__":
    main()
