# -*- coding: utf-8 -*-
"""cover_gold.py — 从原曲输入直接得到金标准水平翻唱的泛化算法。

设计红线（不可违反）
--------------------
1. **绝不读取任何金标准/参考成品音频**。输入只有：原曲（或其 karaoke 分离轨）、
   GAME 音符、RVC 模型。金标准只允许在验收阶段由人耳/外部脚本对照。
2. **优先级不可颠倒**：karaoke 分离 → 漏唱补窄 → 源侧谐波真值 F0 注入（保 mako
   音色）→ 注入确实失败才原曲替换兜底。
3. 不为单曲打补丁：判据只用「源侧谐波列 + GAME 音符 + 4:3 物理关系」，对任何歌适用。

为什么「源侧谐波列」是唯一可靠真值
----------------------------------
RMVPE / GAME / RVC 输出的 F0 读数都可能被同一个 4:3 亚谐波盲区污染（把真值读成
3/4，实测 471→359、522→382、441→315）。在翻唱侧找 F0 域证据是自指。唯一干净的是
**音频的谐波列结构**，且必须在**未被 RVC 重塑的轨**上取——也就是流程第一步的
karaoke 分离轨。

算法流程
--------
  1. karaoke 分离原曲 → 源人声 + 伴奏（源人声从未被 RVC/RMVPE 重塑）
  2. RMVPE 读源人声 → 基准 F0 曲线
  3. GAME 三遍投票 → 音符目标
  4. 逐音符（长音符切 ≤0.6s 子窗）在**源人声**上求长窗谐波真值，做三方裁决：
       · 真值远离 RMVPE(>250c) 且贴 GAME → 4:3 误读，改写成真值
       · 真值贴 RMVPE 而远离 GAME → GAME 幻觉，不动
       · 音符内 RMVPE 抖动（跳变>150c 占比高）而真值稳定 → 用真值重建整段
       · 证据不足 → 不动
  5. 边界 4:3 残帧扩展 + 轻度中值滤波，消除新旧音高间的锯齿
  6. GAME 音符内孤立尖峰清理（快速音阶歌曲的破音来源）
  7. 把真值曲线注入 RVC get_f0，**整曲一次重转换**（保 mako 音色，不做事后 PSOLA）
  8. 混音成品

用法
----
  runtime/python.exe -I tools/cover_gold.py \
      --source <karaoke 源人声.wav> --ins <伴奏.wav> \
      --notes <GAME 音符.json> --out <成品.wav> \
      --model mako.pth --rvc-root <RVC 目录>
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import types

import numpy as np
import soundfile as sf

VERSION = "v1"
SR = 44100
SR16 = 16000
HOP = 160          # 10ms 一帧
FMIN, FMAX = 1127 * np.log(1 + 50 / 700), 1127 * np.log(1 + 1100 / 700)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cents(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1200.0 * np.log2(np.maximum(a, 1e-6) / np.maximum(b, 1e-6))


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()[:16]


def rd_mono(path, sr=SR):
    import librosa
    x, s = sf.read(path, dtype="float32", always_2d=True)
    x = np.ascontiguousarray(x.mean(1))
    if s != sr:
        x = librosa.resample(x, orig_sr=s, target_sr=sr)
    return x


def rd_mono_arr(x, sr=SR16):
    import librosa
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if sr != SR:
        x = librosa.resample(x, orig_sr=SR, target_sr=sr)
    return x


# ---------------------------------------------------------------- 谐波真值
def harmonic_truth(x16, t0, t1, lo=200.0, hi=620.0, step=1.0, max_win=0.6):
    """长窗谐波列求基频真值。

    对 1~8 次谐波加权打分，选总分最高的候选基频。x16 必须是**未被 RVC 重塑**的轨。
    音符超过 max_win 时切片分别求再取中位数——长音符内部会换音，整颗取一个窗会把
    不同音高平均掉（实测 218.23-221.29 整窗得 354 错，分段得 522/446/470）。

    权重按 1..8 次递减，且要求「命中谐波数」作为置信度一并返回，供上层做证据门控。
    """
    a, b = int(t0 * SR16), int(t1 * SR16)
    if b - a < 512:
        return 0.0, 0
    dur = t1 - t0
    if dur > max_win:
        nseg = int(np.ceil(dur / max_win))
        vals, hits = [], []
        edges = np.linspace(t0, t1, nseg + 1)
        for k in range(nseg):
            v, h = harmonic_truth(x16, edges[k], edges[k + 1], lo, hi, step, max_win)
            if v > 0:
                vals.append(v)
                hits.append(h)
        if not vals:
            return 0.0, 0
        return float(np.median(vals)), int(np.median(hits))
    seg = x16[a:b]
    N = 1 << 16
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), N))
    F = np.fft.rfftfreq(N, 1.0 / SR16)
    smax = float(S.max()) or 1.0
    best, bs, bh = 0.0, -1.0, 0
    weights = [1.0, 0.95, 0.85, 0.7, 0.55, 0.42, 0.32, 0.24]
    for f in np.arange(lo, hi, step):
        sc, hit = 0.0, 0
        for k, w in enumerate(weights, start=1):
            m = (F >= f * k * 0.988) & (F <= f * k * 1.012)
            if not m.any():
                continue
            v = float(S[m].max())
            sc += w * v
            if v > 0.02 * smax:
                hit += 1
        if sc > bs:
            bs, best, bh = sc, float(f), hit
    return best, bh


def harmonic_note_f0(x16, t0, t1, lo=180.0, hi=760.0):
    """单颗音符的谐波真值（供翻唱侧复核用）。"""
    v, _hits = harmonic_truth(x16, t0, t1, lo=lo, hi=hi)
    return v


def cover_gaps(notes, t_end, min_gap=0.25):
    """GAME 音符未覆盖的时间区间。

    GAME 会在「人声存在概率」低的地方整段丢掉音符，但源侧其实还在唱
    （实测 CryForMe 218.23-221.99 间隙 3.76s，源侧持续 515-546Hz，
    而算法只在音符内裁决，这段就跟着 RMVPE 掉到 356-400）。
    """
    out = []
    cur = 0.0
    for o in sorted(notes, key=lambda x: x["t0"]):
        t0 = float(o["t0"])
        if t0 - cur >= min_gap:
            out.append((cur, t0))
        cur = max(cur, float(o["t1"]))
    if t_end - cur >= min_gap:
        out.append((cur, t_end))
    return out


def fix_uncovered(target, x16, notes, rmvpe, sub=0.25, tol_c=150.0,
                  verbose=True):
    """无 GAME 音符覆盖区：用源侧谐波真值裁决。

    这些区间算法原本完全不碰，于是 RMVPE 读错就一直错下去。判据与音符内一致：
    源侧谐波真值与 RMVPE 偏离 > tol_c 时改写成真值；源侧自身读不出（换气/
    纯伴奏）则不动。
    """
    dur = len(rmvpe) * 0.01
    gaps = cover_gaps(notes, dur)
    log = []
    for g0, g1 in gaps:
        t = g0
        while t + sub <= g1 + 1e-9:
            a, b = int(t * 100), min(len(target), int((t + sub) * 100))
            if b - a < 6:
                t += sub
                continue
            seg = rmvpe[a:b]
            valid = seg[seg > 0]
            tv, hits = harmonic_truth(x16, t, t + sub)
            if len(valid) < 4 or tv <= 0 or hits < 3:
                t += sub
                continue
            rv = float(np.median(valid))
            dev = float(cents(tv, rv))
            if abs(dev) > tol_c:
                shape = np.clip(seg / rv, 0.94, 1.06) if rv > 0 else 1.0
                shape = np.where(np.isfinite(shape), shape, 1.0)
                target[a:b] = tv * shape
                log.append({"t0": round(t, 2), "t1": round(t + sub, 2),
                            "rmvpe": round(rv, 1), "truth": round(tv, 1),
                            "action": "fix_uncovered", "cents": round(dev, 1),
                            "hits": hits})
            t += sub
    if verbose and log:
        print("[uncovered] 无音符覆盖区修正 %d 个子窗" % len(log), flush=True)
        for x in log[:20]:
            print("  %.2f-%.2f: RMVPE %.0f -> 真值 %.0f (%+.0fc)"
                  % (x["t0"], x["t1"], x["rmvpe"], x["truth"], x["cents"]),
                  flush=True)
    return target, log


# 已回退 fill_voiced_zeros：
# 实测它在 BadApple 上触发 110 段 / 5.69s，多数是 10-40ms 的零星帧，
# 把帧间跳变从 157 推到 572，收益不明而风险明确。阈值 0.25 是从单曲
# 倒推的，不满足泛化要求。有声但 F0=0 的问题留待用更可靠的谐波真值解决。


def scan_physical_fallback(vocal16, orig16, notes, thr=250.0, verbose=True):
    """v14 历史验证过的物理兜底判据（orig_replace_worker.scan_notes_physical）。

    比较【RVC 翻唱干声】与【bsr368 原唱分离轨】的物理谐波列，并叠加
    GAME 硬判据（翻唱偏离 GAME >400c 判注入失败）。两条独立分离链互相
    印证，不依赖单一"真值"——实测 BadApple 135.36-136.42 命中 7 段，
    与金标准 v14 完全一致。这不是为单点新写的判据，而是历史成功链路
    里已验证的兜底。
    """
    ow_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "orig_replace_worker.py")
    spec = importlib.util.spec_from_file_location("_ow", ow_path)
    if spec is None or spec.loader is None:
        return []
    ow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ow)
    segs = ow.scan_notes_physical(vocal16, orig16, notes, thr=thr)
    out = [{"t0": round(a, 2), "t1": round(b, 2), "dur": round(b - a, 2),
            "method": "v14_physical"} for a, b in segs]
    if verbose and out:
        print("[v14scan] 物理兜底 %d 段 / %.2fs"
              % (len(out), sum(x["dur"] for x in out)), flush=True)
    return out


def detect_collapse(vocal16, src16, notes, tol_c=200.0, min_run=2,
                    sub=0.12, verbose=True):
    """翻唱塌陷检测：源侧谐波正常，但翻唱在同一位置塌到别的音高。

    这是「源侧 F0 没错、但 RVC 转换本身唱塌了」的一类缺陷（实测鸟之诗
    20.84-20.92：源侧谐波稳定 273-279、GAME=276，而翻唱塌到 180-185）。
    音高注入治不了它——源侧没有可注入的正确 F0，只能走原曲替换兜底。

    必须**逐子窗**比对而不是整颗音符：长音符内部塌陷会被首尾正常帧平均掉
    （实测 20.43-20.94 整颗比对无异常，但 20.84-20.92 子窗明显塌陷）。

    判据：子窗内翻唱偏离源侧超过 tol_c；源侧自己也不稳定（与 GAME 差 >150c）
    的地方不算，那是源问题。
    """
    out = []
    for o in notes:
        t0, t1 = float(o["t0"]), float(o["t1"])
        g = float(o["hz"])
        n = max(1, int(np.ceil((t1 - t0) / sub)))
        edges = np.linspace(t0, t1, n + 1)
        hit = []
        for k in range(n):
            s0, s1 = float(edges[k]), float(edges[k + 1])
            if s1 - s0 < 0.08:
                continue
            ts = harmonic_note_f0(src16, s0, s1)
            tc = harmonic_note_f0(vocal16, s0, s1)
            if ts <= 0 or tc <= 0:
                continue
            if g > 0 and abs(cents(ts, g)) > 150:
                continue          # 源侧自己就不贴 GAME -> 源问题，不算塌陷
            dev = float(cents(tc, ts))
            if abs(dev) > tol_c:
                hit.append((s0, s1, ts, tc, dev))
        if not hit:
            continue
        # 只合并**相邻**的塌陷子窗；不连续的要各自成段，否则会把中间正常的
        # 内容整片换掉（实测 212.49-216.71 跨 4.2s，就是把不相邻子窗并成一段）。
        groups, cur = [], [hit[0]]
        for h in hit[1:]:
            if h[0] - cur[-1][1] < 0.03:
                cur.append(h)
            else:
                groups.append(cur)
                cur = [h]
        groups.append(cur)
        for grp in groups:
            # 接受条件：连续 >=min_run 个子窗塌陷，或单个子窗塌陷幅度极大
            # （>500c，实测 123.25 翻唱 654 vs 源侧 468）。单子窗塌陷若不处理，
            # 就是 0.1s 级的破音/电音，用户听感明显。
            big = max(abs(h[4]) for h in grp)
            if len(grp) < min_run and big < 500.0:
                continue
            a, b = grp[0][0], grp[-1][1]
            out.append({"t0": round(a, 2), "t1": round(b, 2),
                        "game": round(g, 1),
                        "src": round(float(np.median([h[2] for h in grp])), 1),
                        "cover": round(float(np.median([h[3] for h in grp])), 1),
                        "cents": round(float(np.median([h[4] for h in grp])), 1),
                        "dur": round(b - a, 2), "wins": len(grp)})
    if verbose and out:
        print("[collapse] 翻唱塌陷 %d 段 / %.2fs"
              % (len(out), sum(x["dur"] for x in out)), flush=True)
        for x in out[:20]:
            print("  %.2f-%.2f 源侧 %.0f -> 翻唱 %.0f (%+.0fc, GAME %.0f, %d 子窗)"
                  % (x["t0"], x["t1"], x["src"], x["cover"], x["cents"],
                     x["game"], x["wins"]), flush=True)
    return out


def patch_with_source(vocal, src, segs, sr=SR, fade_ms=15):
    """原曲兜底：问题段的翻唱干声换回源人声，等功率交叉淡化。

    这是流程的**最后兜底**，只在注入与补音都失败后调用。源人声是 karaoke
    分离的原唱，音色不是 mako，所以必须尽量少用。
    """
    n = min(len(vocal), len(src))
    y = vocal[:n].astype(np.float64).copy()
    o = src[:n].astype(np.float64)
    for s in segs:
        a, b = int(s["t0"] * sr), min(n, int(s["t1"] * sr))
        if b <= a:
            continue
        seglen = b - a
        fade = max(1, min(int(fade_ms * sr / 1000.0), int(0.25 * seglen)))
        wc = np.zeros(seglen)
        wo = np.ones(seglen)
        if 2 * fade < seglen:
            t = np.linspace(0, np.pi / 2, fade)
            wc[:fade] = np.cos(t)
            wo[:fade] = np.sin(t)
            wc[seglen - fade:] = np.cos(t)[::-1]
            wo[seglen - fade:] = np.sin(t)[::-1]
        else:
            half = seglen // 2
            t1 = np.linspace(0, np.pi / 2, max(1, half))
            t2 = np.linspace(0, np.pi / 2, max(1, seglen - half))
            wc[:len(t1)] = np.cos(t1)
            wo[:len(t1)] = np.sin(t1)
            wc[len(t1):] = np.cos(t2)[::-1]
            wo[len(t1):] = np.sin(t2)[::-1]
        y[a:b] = vocal[a:b] * wc + o[a:b] * wo
    return y.astype(np.float32)


def window_jitter(f0, a, b):
    """帧区间 [a,b) 内相邻帧跳变 >150c 的占比。"""
    raw = f0[a:b]
    idx = np.where(raw > 0)[0]
    if len(idx) < 4:
        return 0.0, 0
    jumps = np.abs(cents(raw[idx[1:]], raw[idx[:-1]]))
    return float(np.mean(jumps > 150)), len(idx)


# ---------------------------------------------------------------- 漏唱补窄
def detect_missing(src16, f0, notes, mix16=None, win=0.1, hop=0.05,
                   ratio=0.30, min_run=2, min_cover=0.5, verbose=True):
    """源侧漏唱检测：源人声有能量但远低于全曲正常水平，且 F0 读不出。

    这是「发虚 / 唱不出来」，与音高错误是两类缺陷——音高注入治不了它，必须
    走补窄 / 原曲兜底。判据只用源侧自身：源人声能量相对全曲有声段中位数过低，
    且 RMVPE 在该处读不到稳定基频（说明源里确实没有清晰的人声基频）。

    必须排除前奏/间奏/尾奏：那里源人声本来就是 0（原曲只有伴奏），不是漏唱。
    判据是 **GAME 音符覆盖**——GAME 覆盖为 0 说明旋律上此处本就没有人声；
    覆盖 >= min_cover 说明「该唱却没唱出来」，才是真漏唱。
    实测鸟之诗前奏 0-15s GAME 覆盖 0.00（间奏），而 21.2 段覆盖 1.00（真漏唱）。
    """
    n = len(src16)
    hopn, winn = int(hop * SR16), int(win * SR16)
    env, f0med, ts = [], [], []
    for c in range(0, n - winn, hopn):
        seg = src16[c:c + winn]
        env.append(float(np.sqrt(np.mean(seg ** 2))))
        a, b = c // HOP, (c + winn) // HOP
        v = f0[a:b]
        v = v[v > 0]
        f0med.append(float(np.median(v)) if len(v) >= 0.5 * max(b - a, 1) else 0.0)
        ts.append(c / SR16)
    env = np.array(env)
    voiced = env[np.array(f0med) > 0]
    if len(voiced) < 10:
        return []
    ref = float(np.median(voiced))

    def cover(t0, t1):
        return sum(max(0.0, min(t1, float(o["t1"])) - max(t0, float(o["t0"])))
                   for o in notes)

    bad = []
    for i, t in enumerate(ts):
        if f0med[i] > 0 or env[i] >= ratio * ref:
            continue
        bad.append(i)
    runs = []
    for i in bad:
        if runs and i <= runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    out = []
    for s, e in runs:
        if e - s + 1 < min_run:
            continue
        t0, t1 = ts[s], ts[e] + win
        dur = t1 - t0
        cv = cover(t0, t1) / max(dur, 1e-9)
        if cv < min_cover:
            continue          # GAME 说此处本无人声 -> 间奏/前奏/尾奏，不算漏唱
        out.append({"t0": round(t0, 2), "t1": round(t1, 2),
                    "env": round(float(env[s:e + 1].mean()), 4),
                    "ref": round(ref, 4), "cover": round(cv, 2),
                    "dur": round(dur, 2)})
    if verbose and out:
        print("[missing] 源侧漏唱 %d 段 / %.2fs" %
              (len(out), sum(x["dur"] for x in out)), flush=True)
        for x in out[:20]:
            print("  %.2f-%.2f 能量 %.4f (有声中位 %.4f) GAME覆盖 %.2f"
                  % (x["t0"], x["t1"], x["env"], x["ref"], x["cover"]),
                  flush=True)
    return out


# ---------------------------------------------------------------- 真值曲线
def build_truth_curve(x16, rmvpe, notes, refuse_c=250.0, trust_c=90.0, pad=0.04,
                      verbose=True):
    """逐音符裁决，返回 (真值曲线, 决策记录, 被改写的帧区间)。"""
    target = rmvpe.copy()
    log = []
    fix_ranges = []
    for o in notes:
        t0, t1 = float(o["t0"]), float(o["t1"])
        g = float(o["hz"])
        nsub = max(1, int(np.ceil((t1 - t0) / 0.6)))
        edges = np.linspace(t0, t1, nsub + 1)
        for si in range(nsub):
            s0, s1 = float(edges[si]), float(edges[si + 1])
            a, b = int(s0 * 100), int(s1 * 100)
            if b <= a or a >= len(rmvpe):
                continue
            b = min(b, len(rmvpe))
            seg = rmvpe[a:b]
            valid = seg[seg > 0]
            if len(valid) < 3:
                continue
            rv = float(np.median(valid))
            tv, hits = harmonic_truth(x16, max(0.0, s0 - pad), s1 + pad)
            if tv <= 0 or hits < 3:
                continue
            # GAME 目标约束：快速音阶上 0.6s 谐波窗会跨多个音、跳到高次谐波
            # （实测 BadApple 106.6 读 655 而 GAME=468）。偏离 GAME 超过 150c 的
            # 谐波读数不可信，回落到 GAME。
            if g > 0 and abs(cents(tv, g)) > 150:
                tv = float(g)
            dg, dr = abs(cents(g, tv)), abs(cents(rv, tv))
            # ---- 4:3 亚谐波误读 ----
            if (dr >= refuse_c and tv > rv * 1.15 and g > rv * 1.10
                    and dg <= (150.0 if nsub > 1 else 90.0)):
                shape = np.clip(rmvpe[a:b] / rv, 0.94, 1.06) if rv > 0 else 1.0
                shape = np.where(np.isfinite(shape), shape, 1.0)
                target[a:b] = tv * shape
                fix_ranges.append((a, b))
                log.append({"t0": round(s0, 2), "t1": round(s1, 2),
                            "game": round(g, 1), "rmvpe": round(rv, 1),
                            "truth": round(tv, 1), "action": "fix_43",
                            "cents": round(float(cents(tv, rv)), 1),
                            "hits": hits})
                continue
            # ---- GAME 幻觉：不改 ----
            if dr <= trust_c and dg >= refuse_c:
                log.append({"t0": round(s0, 2), "t1": round(s1, 2),
                            "game": round(g, 1), "rmvpe": round(rv, 1),
                            "truth": round(tv, 1),
                            "action": "keep_game_hallucination"})
                continue
            # ---- 音符内抖动：用稳定真值重建 ----
            # GAME 说这颗音符是一个稳定的音，但 RMVPE 逐帧在两个音高间来回跳
            # （实测鸟之诗 31.24-31.75：494/363/496 交替），RVC 用抖动 F0 转换
            # 就是电音。必须用 0.25s 滑动子窗看——整颗音符的首尾稳定帧会把局部
            # 抖动稀释掉（实测整颗 jitter=0.12，局部 0.21）。
            nw = max(1, int(np.ceil((s1 - s0) / 0.25)))
            wedges = np.linspace(s0, s1, nw + 1)
            for wi in range(nw):
                wa, wb = int(wedges[wi] * 100), int(wedges[wi + 1] * 100)
                if wb - wa < 8 or wa >= len(rmvpe):
                    continue
                wb = min(wb, len(rmvpe))
                jitter, nfr = window_jitter(rmvpe, wa, wb)
                raw = rmvpe[wa:wb]
                wv = float(np.median(raw[raw > 0])) if (raw > 0).any() else rv
                # 门控：抖动幅度本身要够大才值得改。实测偏离 <60c 的抖动段改了
                # 只增加风险（改动量 8.5% 偏大），而 >=150c 的段是真缺陷
                # （31.41 达 487c）。60c 是「一个半音的一半」，低于它的抖动
                # 属于自然颤音，听感无碍。
                if jitter > 0.15 and dg <= 120 and abs(cents(tv, wv)) >= 60:
                    rel = np.clip(raw / wv, 0.96, 1.04)
                    rel = np.where(np.isfinite(rel), rel, 1.0)
                    target[wa:wb] = tv * rel
                    fix_ranges.append((wa, wb))
                    log.append({"t0": round(wedges[wi], 2),
                                "t1": round(wedges[wi + 1], 2),
                                "game": round(g, 1), "rmvpe": round(wv, 1),
                                "truth": round(tv, 1), "action": "fix_jitter",
                                "jitter": round(jitter, 2), "hits": hits,
                                "cents": round(float(cents(tv, wv)), 1)})
    # ---- 边界 4:3 残帧扩展 ----
    # GAME 音符边界常切在音高 plateau 中间，边界外几帧 RMVPE 仍读 3/4
    # （实测 214.4-214.6 读 356 而真值 471）。这些帧与修复段真值恰成 4:3，
    # 向两侧扩展纳入，避免 356/471 锯齿。
    if fix_ranges:
        fix_ranges.sort()
        merged = []
        for s, e in fix_ranges:
            if merged and s <= merged[-1][1] + 2:
                merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
            else:
                merged.append((s, e))
        for s, e in merged:
            truth_hz = float(np.median(target[s:e]))
            i = s - 1
            while i >= 0 and target[i] > 0 and abs(cents(target[i], truth_hz * 0.75)) < 100:
                target[i] = truth_hz
                i -= 1
            i = e
            while i < len(target) and target[i] > 0 and abs(cents(target[i], truth_hz * 0.75)) < 100:
                target[i] = truth_hz
                i += 1
        from scipy.ndimage import median_filter
        target = median_filter(target, size=3)
    # ---- GAME 音符内孤立尖峰清理 ----
    # 快速音阶歌曲（BadApple）RMVPE 会在音符内跳到高次谐波/邻音（实测 107.30
    # 读 275 而 GAME=459），这类尖峰注入 RVC 就是破音。若音符整体贴 GAME，
    # 用中位数清理偏离 >100c 的孤立帧。
    for o in notes:
        t0, t1 = float(o["t0"]), float(o["t1"])
        a, b = int(t0 * 100), min(len(target), int(t1 * 100) + 1)
        if b - a < 5:
            continue
        g = float(o["hz"])
        seg = target[a:b]
        valid = seg[seg > 0]
        if len(valid) < 3:
            continue
        med = float(np.median(valid))
        if abs(cents(med, g)) > 150:
            continue
        dev = np.where(seg > 0, np.abs(cents(seg, med)), 0.0)
        seg[(seg > 0) & (dev > 100)] = med
        target[a:b] = seg
    # 已回退 snap_to_game：
    # 它等于「源侧读数乱就信 GAME」，但历史已证明 GAME 有幻觉段
    # （199.03 GAME=301 而真值 466，误改 -758c）。实测触发 30 段、
    # 改写幅度中位 318c/max 882c，chaos 阈值 0.40 无法区分真乱与假乱，
    # 是从 BadApple 单曲倒推的，不满足泛化要求。
    if verbose:
        f43 = [x for x in log if x["action"] == "fix_43"]
        fj = [x for x in log if x["action"] == "fix_jitter"]
        keep = [x for x in log if x["action"] == "keep_game_hallucination"]
        print("[truth] 4:3 误读(修) %d 段, 抖动(修) %d 段, GAME 幻觉(不动) %d 段"
              % (len(f43), len(fj), len(keep)), flush=True)
        for x in f43 + fj:
            print("  %-11s %.2f-%.2f: RMVPE %.0f -> 真值 %.0f (GAME %.0f)"
                  % (x["action"], x["t0"], x["t1"], x["rmvpe"], x["truth"],
                     x["game"]), flush=True)
    return target, log, fix_ranges


# ---------------------------------------------------------------- RVC 注入
def convert_with_f0(target, src44, rvc_root, model, verbose=True):
    """把真值曲线注入 RVC get_f0，整曲一次转换。"""
    import librosa
    rvc = os.path.abspath(rvc_root)
    sys.argv = [sys.argv[0]]
    os.environ["weight_root"] = os.path.join(rvc, "assets", "weights")
    os.environ["index_root"] = os.path.join(rvc, "logs")
    os.environ["rmvpe_root"] = os.path.join(rvc, "assets", "rmvpe")
    os.chdir(rvc)
    sys.path.insert(0, rvc)
    sys.modules.setdefault("webui", types.ModuleType("webui"))
    from configs.config import Config
    from infer.vc.modules import VC
    vc = VC(Config())
    vc.get_vc(model)
    orig = vc.pipeline.get_f0
    pad_frames = vc.pipeline.t_pad // HOP

    def patched(x_in, p_len, f0_up_key, f0_method):
        _, f0bak = orig(x_in, p_len, f0_up_key, f0_method)
        inj = f0bak.copy()
        for i in range(p_len):
            k = i - pad_frames
            if 0 <= k < len(target) and target[k] > 0:
                inj[i] = target[k] * (2 ** (f0_up_key / 12))
        fm = 1127 * np.log1p(inj / 700)
        fm[fm > 0] = (fm[fm > 0] - FMIN) * 254 / (FMAX - FMIN) + 1
        fm[fm <= 1] = 1
        fm[fm > 255] = 255
        return np.rint(fm).astype(np.int32), inj.astype(np.float32)

    tmp = os.path.join(os.path.dirname(os.path.abspath(rvc)), "_cg_seg.wav")
    tmp = os.path.join(rvc, "_cg_seg.wav")
    sf.write(tmp, src44, SR, subtype="FLOAT")
    vc.pipeline.get_f0 = patched
    try:
        info, out = vc.vc_single(0, tmp, 0, "rmvpe", "", 0.5, 0, 0.33, 0.33)
    finally:
        vc.pipeline.get_f0 = orig
        try:
            os.remove(tmp)
        except OSError:
            pass
    if out is None or out[0] is None:
        raise SystemExit("[gold] conversion failed: %s" % str(info)[:300])
    sr_out, data = out
    data = np.asarray(data)
    if data.dtype != np.float32:
        data = data.astype(np.float32) / 32768.0
    # 关键：vc_single 可能返回 48k，必须重采样回 44.1k，否则整体 -145c
    if int(sr_out) != SR:
        data = librosa.resample(data, orig_sr=int(sr_out), target_sr=SR)
    return np.ascontiguousarray(data, dtype=np.float32)


# ---------------------------------------------------------------- 主流程
def fit_ins_gain(vocal, ins, src, sr=SR):
    """自动拟合**伴奏**增益（干声固定 1.0）。

    不能固定用 1.0：分离出的伴奏轨与成品里的伴奏电平并不一致。实测 CryForMe
    固定 1.0 会让前奏比正确成品响 1.72 倍（+4.7dB），听感就是"音高不对/
    没唱上去"——实际是电平问题。

    只拟合伴奏一项：干声系数若一起拟合会被压到 0（实测 0.02/-0.03），因为
    原曲混音里人声占比小、lstsq 会把权重全给伴奏。做法是在「源人声 + 伴奏」
    与「干声 + k×伴奏」之间求 k，使两者在有人声段落上的能量差最小。
    """
    n = min(len(vocal), len(ins), len(src))
    ref = src[:n].astype(np.float64) + ins[:n].astype(np.float64)
    v = vocal[:n].astype(np.float64)
    i = ins[:n].astype(np.float64)
    # 只在有人声的帧上拟合，避免前奏/间奏主导
    hop = int(0.05 * sr)
    nfr = n // hop
    if nfr < 10:
        return 1.0
    ev = np.sqrt(np.mean(v[:nfr * hop].reshape(nfr, hop) ** 2, axis=1))
    act = ev > 0.3 * np.median(ev[ev > 0]) if (ev > 0).any() else np.ones(nfr, bool)
    if act.sum() < 10:
        act = np.ones(nfr, bool)
    A = i[:nfr * hop].reshape(nfr, hop)[act].ravel()
    b = (ref - v)[:nfr * hop].reshape(nfr, hop)[act].ravel()
    den = float(np.dot(A, A))
    if den < 1e-12:
        return 1.0
    k = float(np.dot(A, b) / den)
    return float(np.clip(k, 0.2, 2.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="karaoke 分离的源人声（未被 RVC 重塑）")
    ap.add_argument("--orig-voc", default="", help="bsr368 原唱分离轨（可选；给则启用 v14 物理兜底判据）")
    ap.add_argument("--ins", default="", help="伴奏（可选；给则混音成成品）")
    ap.add_argument("--notes", required=True, help="GAME 音符 json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="mako.pth")
    ap.add_argument("--rvc-root", default=HERE)
    ap.add_argument("--report", default="")
    ap.add_argument("--vocal-out", default="", help="另存翻唱干声")
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--ins-gain", type=float, default=1.0)
    ap.add_argument("--f0-only", action="store_true",
                    help="只算真值曲线并写 npy，不跑 RVC（快速验证判据）")
    ap.add_argument("--no-fallback", action="store_true",
                    help="禁用原曲兜底（仅注入，便于对比）")
    a = ap.parse_args()

    rvc = os.path.abspath(a.rvc_root)
    pf = load("pf_cg", os.path.join(rvc, "pitchfix", "pitchfix.py"))
    notes = json.load(open(a.notes, encoding="utf8"))
    src44 = rd_mono(a.source, SR)
    src16 = rd_mono(a.source, SR16)

    print("[gold] RMVPE 读源人声 ...", flush=True)
    rmvpe = np.asarray(pf.estimate_cover_f0(src16, rvc, device="cuda"), dtype=float)

    target, log, fix_ranges = build_truth_curve(src16, rmvpe, notes)
    target, gap_log = fix_uncovered(target, src16, notes, rmvpe)
    log = log + gap_log
    missing = detect_missing(src16, rmvpe, notes)

    changed = float(np.mean(np.abs(cents(target, rmvpe)) > 100))
    jumps = np.abs(cents(target[1:], target[:-1]))
    both = (target[1:] > 0) & (target[:-1] > 0)
    rep = {
        "version": VERSION,
        "fingerprint": {
            "source": _sha256(a.source), "notes": _sha256(a.notes),
            "model": a.model,
        },
        "changed_pct": round(100 * changed, 3),
        "jump_gt150": int(((jumps > 150) & both).sum()),
        "jump_gt300": int(((jumps > 300) & both).sum()),
        "decisions": log,
        "missing": missing,
    }
    print("[gold] 改动 %.2f%% 帧, 跳变>150c %d 处, >300c %d 处"
          % (100 * changed, rep["jump_gt150"], rep["jump_gt300"]), flush=True)
    if a.f0_only:
        if a.report:
            json.dump(rep, open(a.report, "w", encoding="utf8"),
                      ensure_ascii=False, indent=2)
        np.save(os.path.splitext(a.out)[0] + "_f0.npy", target)
        print("[gold] f0-only 完成", flush=True)
        return

    print("[gold] 注入 RVC 整曲重转换 ...", flush=True)
    vocal = convert_with_f0(target, src44, rvc, a.model)

    # ---- 兜底：源侧正常但翻唱唱塌的段，注入治不了，只能换回源人声 ----
    if not a.no_fallback:
        vocal16 = rd_mono_arr(vocal, SR16)
        if a.orig_voc:
            orig16 = rd_mono(a.orig_voc, SR16)
            collapse = scan_physical_fallback(vocal16, orig16, notes)
        else:
            collapse = detect_collapse(vocal16, src16, notes)
        if collapse:
            vocal = patch_with_source(vocal, src44, collapse)
            rep["collapse"] = collapse
            rep["fallback_sec"] = round(sum(x["dur"] for x in collapse), 2)
            print("[gold] 原曲兜底 %d 段 / %.2fs"
                  % (len(collapse), rep["fallback_sec"]), flush=True)
        else:
            rep["collapse"] = []
            rep["fallback_sec"] = 0.0
    if a.vocal_out:
        sf.write(a.vocal_out, vocal, SR, subtype="FLOAT")
    if a.ins:
        ins = rd_mono(a.ins, SR)
        n = min(len(vocal), len(ins))
        # 伴奏增益必须自动拟合，不能固定 1.0（实测固定 1.0 会让前奏响 1.72 倍）
        gi = fit_ins_gain(vocal, ins, src44)
        rep["ins_gain_fit"] = round(gi, 4)
        print("[gold] 伴奏增益自动拟合 %.4f" % gi, flush=True)
        mix = a.gain * vocal[:n] + gi * ins[:n]
    else:
        mix = a.gain * vocal
    sf.write(a.out, mix, SR, subtype="PCM_16")
    if a.report:
        json.dump(rep, open(a.report, "w", encoding="utf8"),
                  ensure_ascii=False, indent=2)
    print("[gold] written %s (%.1fs)" % (a.out, len(mix) / SR), flush=True)


if __name__ == "__main__":
    main()
