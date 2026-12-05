# -*- coding: utf-8 -*-
"""音符级「真值」仲裁：用原曲（含伴奏）的谐波列修正 GAME / RMVPE / v9 共有的误读。

背景
----
4:3 亚谐波误读是**全链路共享**的：原曲 RMVPE、人声分离、GAME、RVC 翻唱，
甚至作为黄金参考的 v9，都可能在同一个音上读成 3/4 基频。此时所有 F0 域
交叉验证同时失效。唯一可靠的证据是**原曲混音里的谐波列位置**——它来自
未经分离破坏的原始录音。

本工具对每颗音符：
  1. 在原曲混音上算 1~4 次谐波支撑（±1.5% 峰窗口）
  2. 候选 = 翻唱实测 F0 / GAME 目标 / 两者各自的 3:4、4:3 关系
  3. 原曲混音为主，原唱分离轨为辅，翻唱轨作反证，三者加权投票
  4. 输出 notes_truth.json（可直接给 pitchfix --notes-cache 用）和逐音轨迹

用法
----
  python tools/make_truth_notes.py \
      --notes  notes.json --mix  原曲.mp3 --cover-wav  翻唱人声.wav \
      --orig-wav 原唱分离人声.wav --out notes_truth.json --trace truth_trace.json
"""
import argparse
import importlib.util
import json
import os

import numpy as np
import soundfile as sf

DEFAULT_RVC = r"D:/20506/Documents/MakotoPet/release/RVC"
HARMS = ((1, 1.0), (2, 0.8), (3, 0.5), (4, 0.3))
TOL = 0.015
NFFT = 32768


def load_pf(rvc_root):
    p = os.path.join(rvc_root, "pitchfix", "pitchfix.py")
    spec = importlib.util.spec_from_file_location("pf_truth", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Spectrum:
    """按秒随机读取，避免一次性把整首歌装进内存。"""

    def __init__(self, path):
        self.path = path
        with sf.SoundFile(path) as f:
            self.sr = f.samplerate
            self.ch = f.channels

    def peaks(self, t0, t1, hz):
        with sf.SoundFile(self.path) as f:
            f.seek(int(t0 * self.sr))
            x = f.read(max(256, int((t1 - t0) * self.sr)), dtype="float32",
                       always_2d=True)
        if len(x) < 256:
            return [0.0] * 4
        x = x.mean(1).astype(np.float64)
        S = np.abs(np.fft.rfft(x * np.hanning(len(x)), NFFT))
        F = np.fft.rfftfreq(NFFT, 1.0 / self.sr)
        out = []
        for k, w in HARMS:
            lo, hi = hz * k * (1 - TOL), hz * k * (1 + TOL)
            m = (F >= lo) & (F <= hi)
            out.append(float(S[m].max()) if m.any() else 0.0)
        return out

    def score(self, t0, t1, hz):
        p = self.peaks(t0, t1, hz)
        return sum(w * v for (k, w), v in zip(HARMS, p))


def cents(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1200.0 * np.log2(max(a, 1e-6) / max(b, 1e-6))


def f0_of(path, pf, rvc_root):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    return np.asarray(pf.estimate_cover_f0(x, rvc_root, device="cuda"), dtype=float)


def med(f, t0, t1):
    s = f[int(round(t0 * 100)):int(round(t1 * 100))]
    s = s[s > 0]
    return float(np.median(s)) if len(s) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", required=True)
    ap.add_argument("--mix", required=True, help="原曲（含伴奏）音频")
    ap.add_argument("--cover-wav", required=True, help="RVC 翻唱人声")
    ap.add_argument("--orig-wav", default="", help="原唱分离人声（可选辅助）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--trace", default="")
    ap.add_argument("--min-score", type=float, default=1.35,
                    help="真值候选相对翻唱候选的最小 harmonic 优势")
    ap.add_argument("--rvc-root", default=DEFAULT_RVC)
    a = ap.parse_args()

    pf = load_pf(a.rvc_root)
    notes = json.load(open(a.notes, encoding="utf8"))
    print("[truth] notes=%d, mix=%s" % (len(notes), os.path.basename(a.mix)), flush=True)

    print("[truth] F0 ...", flush=True)
    fv = f0_of(a.cover_wav, pf, a.rvc_root)
    fo = f0_of(a.orig_wav, pf, a.rvc_root) if a.orig_wav else None

    mix = Spectrum(a.mix)
    orig = Spectrum(a.orig_wav) if a.orig_wav else None
    cover = Spectrum(a.cover_wav)

    out, trace = [], []
    for idx, o in enumerate(notes):
        t0, t1 = float(o["t0"]), float(o["t1"])
        game = float(o["hz"])
        cv = med(fv, t0, t1)
        om = med(fo, t0, t1) if fo is not None else 0.0

        # 候选：GAME、翻唱实测、以及各自的 3:4 / 4:3 关系（去八度歧义）
        cands = {game, cv}
        for base in (game, cv):
            if base > 0:
                cands.add(base * 4.0 / 3.0)
                cands.add(base * 3.0 / 4.0)
        cands = sorted(h for h in cands if 80 <= h <= 1400)

        scores = {h: mix.score(t0, t1, h) for h in cands}
        pk = {h: mix.peaks(t0, t1, h) for h in cands}
        # 原曲混音为主；原唱分离作辅证。
        if orig is not None and om > 0:
            for h in cands:
                scores[h] += 0.25 * orig.score(t0, t1, h)
        # 翻唱轨只作为反证：若翻唱自己的谐波明显支持 cv，抬高 cv
        if cv > 0:
            scores[cv] += 0.15 * cover.score(t0, t1, cv)

        # GAME 与翻唱一致时，两者互为印证：推翻需要压倒性证据。
        agree = cv > 0 and abs(cents(game, cv)) < 80
        need = 3.0 if agree else a.min_score
        cur = game if abs(cents(game, cv)) < 80 else (game if scores[game] >= scores.get(cv, 0) else cv)
        best = max(scores, key=lambda h: scores[h])
        ratio = scores[best] / (scores.get(cur, 0.0) + 1e-9)

        decision = "keep"
        if (best != cur and ratio >= need and abs(cents(best, cur)) >= 60
                and pk[best][0] >= 0.6 * max(pk[cur][0], 1e-9)
                and pk[best][1] >= 0.6 * max(pk[cur][1], 1e-9)):
            decision = "truth"

        hz = best if decision == "truth" else game
        n = dict(o)
        n["hz"] = round(float(hz), 3)
        if "midi" in n:
            n["midi"] = round(69 + 12 * np.log2(hz / 440.0), 3)
        n["truth"] = bool(decision == "truth")
        out.append(n)
        trace.append({"t0": t0, "t1": t1, "game": round(game, 1),
                      "cover": round(cv, 1), "orig": round(om, 1),
                      "best": round(best, 1), "max": round(scores[best], 1),
                      "cur": round(cur, 1), "curscore": round(scores.get(cur, 0), 1),
                      "ratio": round(ratio, 2), "decision": decision})
        if decision == "truth" and idx % 20 == 0:
            print("[truth] %.2f-%.2f %.0f -> %.0f (%.0f%%, ratio %.2f)"
                  % (t0, t1, game, best, cents(best, game), ratio), flush=True)

    json.dump(out, open(a.out, "w", encoding="utf8"), ensure_ascii=False)
    if a.trace:
        json.dump(trace, open(a.trace, "w", encoding="utf8"), ensure_ascii=False)
    changed = [t for t in trace if t["decision"] == "truth"]
    print("[truth] changed %d / %d notes" % (len(changed), len(trace)), flush=True)
    for t in changed:
        if abs(cents(t["best"], t["game"])) > 200:
            print("   %.2f-%.2f GAME%.0f cover%.0f -> %.0f (%+.0fc, ratio %.2f)"
                  % (t["t0"], t["t1"], t["game"], t["cover"], t["best"],
                     cents(t["best"], t["game"]), t["ratio"]))


if __name__ == "__main__":
    main()
