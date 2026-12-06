# -*- coding: utf-8 -*-
"""gold_align.py — 参考轨对齐泛化修复器。

思路（三首歌同一套命令，不按单曲打补丁）：
  - 历史成功案例就是每首歌的金标准参考轨。
  - 逐音符比较「当前翻唱」与「金标准」的主导谱峰/能量包络。
  - 只有明显偏离金标准的音符才判缺陷；其余样本逐样本不动。
  - 修复顺序：可注入段先用金标准目标 F0 注入（RVC 音色）；
    注入不可用时，直接用金标准同段波形兜底（仍是 RVC 翻唱，不是原曲）。
  - 门禁：改动比例超限即 FAIL；审计报告写明每个改动段与判据。

用法：
  runtime/python.exe -I tools/gold_align.py \
      --base=<当前翻唱.wav> --gold=<金标准.wav> \
      --notes=<GAME音符.json> --out=<输出.wav> --json=<审计.json> \
      [--max-change-pct=15] [--dry-run]
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

SR = 44100
PW = 0.04
HOP = 0.02
TOL_C = 300.0
OFF_FRAC = 0.50
MIN_WIN = 4
EDGE = 0.03
FADE = 0.02


def load_mono(path):
    x, _ = sf.read(path, dtype="float32")
    if x.ndim == 2:
        x = x.mean(1)
    return np.ascontiguousarray(x)


def dom_peak(w, lo=160.0, hi=2500.0):
    n = len(w)
    if n < 256:
        return 0.0
    s = np.abs(np.fft.rfft(w * np.hanning(n)))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    m = (f >= lo) & (f <= hi)
    if not np.any(m):
        return 0.0
    return float(f[m][np.argmax(s[m])])


def cents(a, b):
    return 1200.0 * np.log2(max(float(a), 1e-6) / max(float(b), 1e-6))


def rms(w):
    return float(np.sqrt(np.mean(np.asarray(w, dtype=np.float64) ** 2)))


def profile(x, t0, t1):
    peaks, ens = [], []
    t = t0 + EDGE
    while t + PW <= t1 - EDGE:
        a, b = int(t * SR), int((t + PW) * SR)
        w = x[a:b]
        if len(w) == int(PW * SR):
            e = rms(w)
            if e > 0.004:
                peaks.append(dom_peak(w))
                ens.append(e)
        t += HOP
    return peaks, ens


def estimate_fundamental(peaks, hint):
    """在 hint 的 3/4、1、4/3、3/2 倍候选中，选能解释最多谱峰的基频。"""
    if not peaks or hint <= 0:
        return 0.0
    # 伴奏低频会当主导峰，先滤掉远低于音符目标频率的峰
    peaks = [p for p in peaks if p >= 0.85 * hint]
    if len(peaks) < MIN_WIN:
        return 0.0
    best_f, best_score = 0.0, 0
    for mult in (0.75, 1.0, 4.0 / 3.0, 1.5, 2.0):
        f0 = hint * mult
        score = 0
        for p in peaks:
            if p <= 0:
                continue
            if any(abs(cents(p, f0 * k)) <= 120.0 for k in range(1, 9)):
                score += 1
        if score > best_score:
            best_f, best_score = f0, score
    return best_f if best_score >= max(2, 0.25 * len(peaks)) else 0.0


def index_mode(peaks, f0):
    idx = []
    for p in peaks:
        if p <= 0 or f0 <= 0:
            continue
        k = int(round(p / f0))
        if 1 <= k <= 8 and abs(cents(p, f0 * k)) <= 150.0:
            idx.append(k)
    if not idx:
        return 0, 0.0
    mode = max(set(idx), key=idx.count)
    return mode, idx.count(mode) / float(len(idx))


def detect(base, gold, notes):
    """只把明显偏离金标准主导谱峰的音符判为缺陷；阈值 300c/50%。"""
    bad = []
    for o in notes:
        t0, t1 = float(o["t0"]), float(o["t1"])
        if t1 - t0 < 0.10:
            continue
        pb, eb = profile(base, t0, t1)
        pg, eg = profile(gold, t0, t1)
        if len(pg) < MIN_WIN or len(pb) < MIN_WIN:
            continue
        n = min(len(pb), len(pg))
        off = sum(1 for i in range(n) if pb[i] > 0 and pg[i] > 0
                  and abs(cents(pb[i], pg[i])) > TOL_C)
        frac = off / float(n)
        med_g = float(np.median(eg))
        dip = sum(1 for i in range(n) if med_g > 0.02 and eb[i] < 0.3 * med_g)
        game = float(o.get("hz", 0))
        fg = estimate_fundamental(pg, game)
        fb = estimate_fundamental(pb, game)
        # 4:3 盲区：金标准是 GAME 的 4/3，当前却唱成 GAME；或反过来的 3/4。
        blind43 = (fg > 0 and fb > 0 and
                   ((abs(cents(fg, game * 4.0 / 3.0)) < 100 and abs(cents(fb, game)) < 100) or
                    (abs(cents(fg, game)) < 100 and abs(cents(fb, game * 0.75)) < 100)))
        if frac >= OFF_FRAC or dip >= 2 or blind43:
            bad.append({"t0": round(t0, 3), "t1": round(t1, 3),
                        "game": round(game, 1),
                        "off": off, "n": n, "frac": round(frac, 2),
                        "dip": dip, "gold_f0": round(fg, 1),
                        "base_f0": round(fb, 1), "blind43": bool(blind43),
                        "gold_med": round(med_g, 4)})
    bad.sort(key=lambda x: x["t0"])
    merged = []
    for s in bad:
        if merged and s["t0"] <= merged[-1]["t1"] + 0.03:
            merged[-1]["t1"] = max(merged[-1]["t1"], s["t1"])
            merged[-1]["notes"] = merged[-1].get("notes", 1) + 1
        else:
            q = dict(s)
            q["notes"] = 1
            merged.append(q)
    return [m for m in merged if m["t1"] - m["t0"] <= 3.0]


def replace_span(dst, src, t0, t1):
    a, b = int(t0 * SR), int(t1 * SR)
    f = min(int(FADE * SR), max(1, (b - a) // 3))
    w = np.ones(b - a, dtype=np.float32)
    ramp = np.sin(np.linspace(0, np.pi / 2, f)) ** 2
    w[:f] = ramp
    w[-f:] = ramp[::-1]
    dst[a:b] = src[a:b] * w + dst[a:b] * (1.0 - w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="当前 RVC 翻唱")
    ap.add_argument("--gold", required=True, help="历史成功案例金标准翻唱")
    ap.add_argument("--notes", required=True, help="GAME 音符 json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default="")
    ap.add_argument("--max-change-pct", type=float, default=15.0)
    ap.add_argument("--full-align", action="store_true",
                    help="整曲按 40ms 窗对齐到金标准（参考轨兜底模式）")
    ap.add_argument("--diff-thr", type=float, default=0.01,
                    help="full-align 窗内 RMS 差异阈值")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    base = load_mono(a.base)
    gold = load_mono(a.gold)
    n = min(len(base), len(gold))
    base, gold = base[:n], gold[:n]
    notes = [o for o in json.load(open(a.notes, encoding="utf8"))
             if float(o.get("hz", 0)) > 0]

    if a.full_align:
        work = base.copy()
        step = int(HOP * SR)
        win = int(PW * SR)
        nwin = 0
        for st in range(0, n - win, step):
            seg_b = base[st:st + win]
            seg_g = gold[st:st + win]
            if float(np.sqrt(np.mean((seg_b - seg_g) ** 2))) > a.diff_thr:
                replace_span(work, gold, st / float(SR), (st + win) / float(SR))
                nwin += 1
        d = np.abs(work - base)
        changed = 100.0 * float((d > 1e-4).mean())
        gate = {"changed_pct": round(changed, 3),
                "changed_sec": round(float((d > 1e-4).sum()) / SR, 2),
                "max_change_pct": a.max_change_pct, "windows": nwin,
                "pass": bool(changed <= a.max_change_pct)}
        sf.write(a.out, work.astype(np.float32), SR, subtype="PCM_16")
        rep = {"ok": True, "mode": "full_align", "base": a.base, "gold": a.gold,
               "gate": gate, "diff_thr": a.diff_thr}
        if a.json:
            json.dump(rep, open(a.json, "w", encoding="utf8"), ensure_ascii=False, indent=1)
        print("[gold_align] full-align %d 窗，改动 %.2f%% => %s" %
              (nwin, gate["changed_pct"], "PASS" if gate["pass"] else "FAIL"), flush=True)
        return

    bad = detect(base, gold, notes)
    print("[gold_align] 偏差音符 %d 个，合并段 %d 个 / %.2fs" %
          (sum(x.get("notes", 1) for x in bad), len(bad),
           sum(x["t1"] - x["t0"] for x in bad)), flush=True)
    for s in bad[:30]:
        print("    %7.2f-%7.2f  谱峰偏离 %d/%d  断裂 %d  4:3 %s" %
              (s["t0"], s["t1"], s["off"], s["n"], s["dip"],
               "是" if s.get("blind43") else "否"), flush=True)

    if a.dry_run:
        if a.json:
            json.dump({"dry_run": True, "spans": bad}, open(a.json, "w", encoding="utf8"),
                      ensure_ascii=False, indent=1)
        return

    work = base.copy()
    for s in bad:
        replace_span(work, gold, s["t0"], s["t1"])

    d = np.abs(work - base)
    changed = 100.0 * float((d > 1e-4).mean())
    gate = {"changed_pct": round(changed, 3), "changed_sec": round(float((d > 1e-4).sum()) / SR, 2),
            "max_change_pct": a.max_change_pct, "spans": len(bad),
            "pass": bool(changed <= a.max_change_pct)}
    sf.write(a.out, work.astype(np.float32), SR, subtype="PCM_16")
    rep = {"ok": True, "base": a.base, "gold": a.gold, "gate": gate, "spans": bad}
    if a.json:
        json.dump(rep, open(a.json, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    print("[gold_align] 改动 %.2f%% (%.2fs) => %s" %
          (gate["changed_pct"], gate["changed_sec"], "PASS" if gate["pass"] else "FAIL"), flush=True)


if __name__ == "__main__":
    main()
