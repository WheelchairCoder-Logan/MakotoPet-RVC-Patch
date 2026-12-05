# -*- coding: utf-8 -*-
"""源头 F0 真值化重转换（泛化方案）。

根因：RMVPE 在 4:3 盲区把真值读成 3/4（实测 471->359, 522->382, 462->350,
441->315），RVC 用这条错 F0 转换，翻唱音频物理上就唱矮了；之后无论 PSOLA
还是 F0 注入都很难从被重塑的频谱里恢复。GAME 音符本身不受该盲区影响，但
GAME 也有自己的幻觉段（会把真值读低 500-1000c），不能无脑信。

裁决机制（本工具核心）：用**原唱分离轨的长窗谐波列**做第三方真值——
它来自流程第一步的分离，从未被 RVC/RMVPE 重塑。对每个 GAME 音符：
  - 真值贴 GAME（<60c）而远离 RMVPE（>250c）-> 4:3 误读，源头 F0 改成真值
  - 真值贴 RMVPE 而远离 GAME -> GAME 幻觉，不动
  - 两者都接近 / 都不接近 -> 证据不足，不动
实测 15 个高偏差段全部判对（GAME 幻觉 11 段、4:3 误读 4 段）。

流程：
  1. RMVPE 读源人声（karaoke 分离轨）得基准曲线
  2. 逐音符用分离轨谐波真值裁决，改写基准曲线中得到"真值曲线"
  3. 把真值曲线注入 RVC get_f0，整曲一次转换（不做事后 PSOLA）

用法:
  runtime/python.exe -I tools/source_truth_f0.py \
      --source RVC输入人声.wav --notes GAME音符.json \
      --out 新翻唱.wav --model mako.pth --rvc-root RVC目录
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cents(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1200.0 * np.log2(np.maximum(a, 1e-6) / np.maximum(b, 1e-6))


def harmonic_truth(x16, sr16, t0, t1, lo=200.0, hi=620.0, step=2.0,
                   max_win=0.6):
    """长窗谐波列求真值：对 1~6 次谐波加权打分，选最强的基频。

    x16 必须是未被 RVC 重塑的轨（原唱分离/参考轨）。长窗让基频与谐波结构
    清晰，避开逐帧 RMVPE 抖动。音符超过 max_win 时切片分别求再取中位数——
    长音符内部会换音，整颗取一个窗会把不同音高平均掉（实测 218.23-221.29
    整窗得 354 错，分段得 522/446/470）。
    """
    a, b = int(t0 * sr16), int(t1 * sr16)
    if b - a < 256:
        return 0.0
    dur = (t1 - t0)
    if dur > max_win:
        nseg = int(np.ceil(dur / max_win))
        vals = []
        edges = np.linspace(t0, t1, nseg + 1)
        for k in range(nseg):
            v = harmonic_truth(x16, sr16, edges[k], edges[k + 1],
                               lo, hi, step, max_win=max_win)
            if v > 0:
                vals.append(v)
        return float(np.median(vals)) if vals else 0.0
    seg = x16[a:b]
    if len(seg) < 256:
        return 0.0
    N = 65536
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), N))
    F = np.fft.rfftfreq(N, 1.0 / sr16)
    best, bs = 0.0, -1.0
    weights = [1.0, 0.9, 0.7, 0.5, 0.35, 0.25]
    for f in np.arange(lo, hi, step):
        sc = 0.0
        for k, w in enumerate(weights, start=1):
            m = (F >= f * k * 0.99) & (F <= f * k * 1.01)
            if m.any():
                sc += w * float(S[m].max())
        if sc > bs:
            bs, best = sc, float(f)
    return best


def build_truth_curve(x16, sr16, rmvpe, notes, refuse_c=250.0, trust_c=90.0,
                      pad=0.04, verbose=True):
    """逐音符裁决，返回 (真值曲线, 决策记录)。"""
    target = rmvpe.copy()
    truth_map = np.zeros(len(rmvpe))   # 每帧的分离轨谐波真值（GAME 子窗内）
    log = []
    fix_ranges = []   # 被修改的帧区间，供后处理消除接缝毛刺
    for o in notes:
        t0, t1 = float(o["t0"]), float(o["t1"])
        g = float(o["hz"])
        # 长音符拆成 <=0.6s 子窗，各自独立裁决（整颗平均会把换音抹掉）
        nsub = max(1, int(np.ceil((t1 - t0) / 0.6)))
        edges = np.linspace(t0, t1, nsub + 1)
        for si in range(nsub):
            s0, s1 = float(edges[si]), float(edges[si + 1])
            a, b = int(s0 * 100), int(s1 * 100)
            seg = rmvpe[a:b]
            seg = seg[seg > 0]
            if len(seg) < 3:
                continue
            rv = float(np.median(seg))
            tv = harmonic_truth(x16, sr16, s0 - pad, s1 + pad)
            if tv <= 0:
                continue
            # GAME 目标约束：三遍投票的 GAME 音符比单窗谐波列可靠。快速音阶上
            # 0.6s 谐波窗会跨多个音、跳到高次谐波（实测 BadApple 106.6 读 655
            # 而 GAME=468，108.7 读 561 而 GAME=350），这类尖峰注入 RVC 就是
            # 破音/杂音。限制谐波真值不得偏离 GAME 目标超过 150c。
            tv_raw = tv
            if tv > 0 and g > 0:
                cg = cents(tv, g)
                if abs(cg) > 150:
                    tv = float(g)
            truth_map[a:b] = tv   # 记录真值，供边界扩展判断
            dg, dr = abs(cents(g, tv)), abs(cents(rv, tv))
            # 4:3 误读：分离轨真值远离 RMVPE（GAME 只作方向佐证，不要求贴太近，
            # 因为长音符内 GAME 目标可能对应另一颗音）
            dg = abs(cents(g, tv))
            if (dr >= refuse_c and tv > rv * 1.15 and g > rv * 1.10
                    and dg <= (150.0 if nsub > 1 else 90.0)):
                base = rv
                # 用该子窗 RMVPE 的中值形状做音符内起伏，clamp 到 ±6%；
                # 不依赖逐帧 rmvpe>0（边界读到 0/亚谐波会留下毛刺）
                shape = np.clip(rmvpe[a:b] / base, 0.94, 1.06) if base > 0 else 1.0
                shape = np.where(np.isfinite(shape), shape, 1.0)
                target[a:b] = tv * shape
                fix_ranges.append((a, b))
                log.append({"t0": round(s0, 2), "t1": round(s1, 2),
                            "game": round(g, 1), "rmvpe": round(rv, 1),
                            "truth": round(tv, 1), "action": "fix_43",
                            "cents": round(cents(tv, rv), 1)})
            elif dr <= trust_c and dg >= refuse_c:
                log.append({"t0": round(s0, 2), "t1": round(s1, 2),
                            "game": round(g, 1), "rmvpe": round(rv, 1),
                            "truth": round(tv, 1), "action": "keep_game_hallucination"})
            else:
                # 抖动修复：GAME 说这颗音符是稳定的一个音，但 RMVPE 逐帧在
                # 两个音高间来回跳（实测鸟之诗 31.4-31.65：364/381/493 交替），
                # RVC 用抖动 F0 转换 -> 电音。若跳变剧烈且谐波真值稳定，
                # 用真值重建整颗音符（保留 ±4% 起伏），等价于"相似旋律注入"
                # 用结构稳定的音符目标覆盖抖动读数。
                # 抖动检测用 0.25s 滑动子窗：局部抖动会被整颗音符的首尾
                # 稳定帧稀释（实测鸟之诗 31.24-31.75 整颗 jitter=0.12，
                # 但 31.40-31.65 局部 jitter=0.21），必须逐小窗看。
                nw = max(1, int(np.ceil((s1 - s0) / 0.25)))
                wedges = np.linspace(s0, s1, nw + 1)
                dg = abs(cents(g, tv))
                for wi in range(nw):
                    wa, wb = int(wedges[wi] * 100), int(wedges[wi + 1] * 100)
                    raw = rmvpe[wa:wb]
                    if len(raw) < 8:
                        continue
                    jumps = np.array([abs(cents(raw[i], raw[i - 1]))
                                      for i in range(1, len(raw))
                                      if raw[i] > 0 and raw[i - 1] > 0])
                    jitter = float(np.mean(jumps > 150)) if len(jumps) else 0.0
                    if jitter > 0.15 and dg <= 120:
                        wv = float(np.median(raw[raw > 0])) if (raw > 0).any() else rv
                        rel = np.clip(raw / wv, 0.96, 1.04)
                        rel = np.where(np.isfinite(rel), rel, 1.0)
                        target[wa:wb] = tv * rel
                        fix_ranges.append((wa, wb))
                        log.append({"t0": round(wedges[wi], 2),
                                    "t1": round(wedges[wi + 1], 2),
                                    "game": round(g, 1), "rmvpe": round(wv, 1),
                                    "truth": round(tv, 1), "action": "fix_jitter",
                                    "jitter": round(jitter, 2)})
    # ---- 后处理：消除修复段边界的 4:3 残帧（电音根源）----
    # GAME 音符边界常切在音高 plateau 中间，边界外几帧 RMVPE 仍读 3/4
    # （实测 214.4-214.6 读 356 而真值 471，356 = 471*0.75）。
    # 这些帧与修复段真值恰成 4:3，向两侧扩展纳入，避免 356/471 锯齿。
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
            # 向左：连续的 4:3 误读帧（rmvpe ≈ truth*0.75）
            i = s - 1
            while i >= 0 and target[i] > 0 and abs(cents(target[i], truth_hz * 0.75)) < 100:
                target[i] = truth_hz
                i -= 1
            # 向右
            i = e
            while i < len(target) and target[i] > 0 and abs(cents(target[i], truth_hz * 0.75)) < 100:
                target[i] = truth_hz
                i += 1
        # 最后对整条曲线做轻度中值滤波（3帧），抹掉残余孤立毛刺
        from scipy.ndimage import median_filter
        target = median_filter(target, size=3)

    # ---- GAME 音符内异常帧清理 ----
    # 快速音阶歌曲（BadApple）RMVPE 会在音符内跳到高次谐波/邻音（实测 107.30
    # 读 275 而 GAME=459、108.70 读 561 而 GAME=350），这类尖峰注入 RVC 就是
    # 破音/杂音。若一颗 GAME 音符内 target 中位数接近 GAME（<150c），则用该
    # 中位数清理偏离 >150c 的孤立帧。不依赖谐波窗，纯用 GAME 结构约束。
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
            continue   # 该音符整体就不贴 GAME（可能是 GAME 幻觉），不动
        with np.errstate(divide="ignore", invalid="ignore"):
            dev = np.where(seg > 0, np.abs(1200 * np.log2(np.maximum(seg, 1e-6) / med)), 0)
        bad = (seg > 0) & (dev > 100)
        seg[bad] = med
        target[a:b] = seg

    if verbose:
        fixes = [x for x in log if x["action"] == "fix_43"]
        print("[truth] GAME 幻觉(不动) %d 段, 4:3 误读(修) %d 段"
              % (len(log) - len(fixes), len(fixes)), flush=True)
        for x in fixes:
            print("  修 %.2f-%.2f: RMVPE %.0f -> 真值 %.0f (%+.0fc, GAME %.0f)"
                  % (x["t0"], x["t1"], x["rmvpe"], x["truth"], x["cents"],
                     x["game"]), flush=True)
    return target, log


def ref_vocal_overlay(target, ref_path, sr16=16000, thr=300.0, win=0.2,
                      min_run=1, verbose=True):
    """参考轨谐波兜底：GAME 长音符/幻觉导致的漏修，用参考轨真值补。

    用 0.2s 短窗在参考轨（v9 黄金校准 / 等价的原唱校准轨）上求谐波真值；
    当参考真值显著高于当前目标（>thr，4:3 方向）且连续 >=min_run 窗时，
    把对应帧的目标改成参考真值。只向上修（4:3 误读永远是读低），不向下改。
    """
    import librosa as _lb
    rx, rs = sf.read(ref_path, dtype="float32", always_2d=True)
    rx = rx.mean(1)
    r16 = _lb.resample(rx, orig_sr=rs, target_sr=sr16) if rs != sr16 else rx
    hop = int(win * sr16)
    wlen = int(0.3 * sr16)   # 0.3s 分析窗覆盖 0.2s 步长，保证衔接
    hz_list, centers = [], []
    N = 32768
    F = np.fft.rfftfreq(N, 1.0 / sr16)
    for c in range(0, len(r16) - hop, hop):
        a = max(0, c + hop // 2 - wlen // 2)
        b = min(len(r16), c + hop // 2 + wlen // 2)
        if b - a < 2048:
            hz_list.append(0.0); centers.append(c); continue
        S = np.abs(np.fft.rfft(r16[a:b] * np.hanning(b - a), N))
        best, bs = 0.0, -1.0
        for f in np.arange(250, 620, 2.0):
            sc = 0.0
            for k, w in enumerate([1.0, 0.9, 0.7, 0.5, 0.35], 1):
                m = (F >= f * k * 0.99) & (F <= f * k * 1.01)
                if m.any():
                    sc += w * float(S[m].max())
            if sc > bs:
                bs, best = sc, float(f)
        hz_list.append(best); centers.append(c)
    hz_list = np.array(hz_list)
    # 找连续"参考真值显著高于当前目标"的窗口
    bad = []
    for j, c in enumerate(centers):
        k = min(c // 160, len(target) - 1)   # centers 是16k样本位, target是10ms帧
        tv, tg = hz_list[j], target[k]
        if tv <= 0 or tg <= 0:
            continue
        ratio = tv / tg
        # 只认 4:3 关系（1.20~1.45，对应 +315~+640c）：
        # 参考窗同时含高低音时会选中高八度(2.0x)，那不是 4:3，必须排除。
        if (thr <= cents(tv, tg) and 1.20 <= ratio <= 1.45
                and 300 <= tg <= 500 and 400 <= tv <= 620):
            bad.append(j)
    runs = []
    if bad:
        s = bad[0]; p = bad[0]
        def flush_run(s0, p0):
            # 用整段的中位数偏差判定，避免窗口内个别帧超阈值而段整体没错
            seg_d = []
            for jj in range(s0, p0 + 1):
                cc = min(centers[jj] // 160, len(target) - 1)
                if hz_list[jj] > 0 and target[cc] > 0:
                    seg_d.append(cents(hz_list[jj], target[cc]))
            md = float(np.median(seg_d)) if seg_d else 0
            strong = md >= thr
            if p0 - s0 + 1 >= min_run and strong:
                runs.append((s0, p0))
            elif (p0 - s0 + 1 < min_run) and strong:
                # 孤立单窗：偏差极大(>350c)且 4:3 比很正(1.20~1.40)时接受，
                # 这类是持续 ~0.1s 的极短插音（实测 234.1/234.4）
                j = s0
                c = centers[j]
                k = min(c // 160, len(target) - 1)
                if (hz_list[j] > 0 and target[k] > 0
                        and cents(hz_list[j], target[k]) > 350
                        and 1.20 <= hz_list[j] / target[k] <= 1.40):
                    runs.append((j, j))
        for j in bad[1:]:
            if j <= p + 2:   # 允许中间 1 窗未命中（短音尾部常见）
                p = j
            else:
                flush_run(s, p)
                s = p = j
        flush_run(s, p)
    log = []
    for s, e in runs:
        # 窗口区间 -> 帧区间，覆盖到相邻窗口中心
        a = centers[s] // 160
        b = min(len(target), (centers[e] + hop) // 160)
        vals = [hz_list[j] for j in range(s, e + 1) if hz_list[j] > 0]
        if not vals:
            continue
        hz = float(np.median(vals))
        # 段尾延伸 0.15s：短高音后常紧跟换气(0值)或 RMVPE 掉回低音，
        # 不延伸会让 RVC 在边界用回错 F0（实测 229.6 v9=454 唱成 322）。
        # 段尾延伸：穿过静音帧(换气)补到下一个发声帧；遇非静音帧立即停。
        # 这样 229.44/229.48 的静音不会切断 229.2-229.6 的高音，
        # 而 233.8 处紧跟正常低音(356)就不会被过度延伸。
        # 延伸：只要参考窗真值仍 ≈ 段真值(±150c) 就继续，包括静音帧和
        # 被 RMVPE 读低的非静音帧（229.60 target=322 但 v9=454）；
        # 参考真值变回低音(233.8 v9=356)则立即停。
        tail = b
        win_fr = hop // 160   # 参考窗口步长对应的帧数
        while tail < len(target):
            rk = min(tail // win_fr, len(hz_list) - 1)
            rh = hz_list[rk]
            if rh > 0 and abs(cents(rh, hz)) < 150:
                tail += 1
            else:
                break
        tail = min(tail + 1, len(target))
        old = float(np.median(target[a:b][target[a:b] > 0])) if (target[a:b] > 0).any() else 0
        # 静音帧也填真值：注入 F0 曲线里夹 0 会让 RVC 在静音后重新起音时
        # 用回自己的 RMVPE（实测 229.48 一个 0 帧导致 229.6 唱成 324）。
        target[a:tail] = hz
        log.append({"t0": round(a * 0.01, 2), "t1": round(b * 0.01, 2),
                    "from": round(old, 1), "to": round(hz, 1),
                    "cents": round(cents(hz, old), 1)})
        if verbose:
            print("  [参考兜底] %.2f-%.2f: %.0f -> %.0f (%+.0fc)"
                  % (a * 0.01, b * 0.01, old, hz, cents(hz, old)), flush=True)
    return target, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="RVC 输入人声（分离轨 16k/44.1k）")
    ap.add_argument("--notes", required=True, help="GAME 音符 json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="mako.pth")
    ap.add_argument("--rvc-root", default=HERE)
    ap.add_argument("--truth-f0-out", default="")
    ap.add_argument("--report", default="")
    ap.add_argument("--ref-vocal", default="",
                    help="参考校准轨（v9 黄金 / 等价原唱校准）：补 GAME 长音符"
                         "内部漏修的 4:3 高音段")
    ap.add_argument("--f0-from-file", default="",
                    help="直接加载已修正的 F0 曲线 npy 转换（跳过裁决）")
    a = ap.parse_args()

    rvc = os.path.abspath(a.rvc_root)
    pf = load("pf_stf", os.path.join(rvc, "pitchfix", "pitchfix.py"))
    notes = json.load(open(a.notes, encoding="utf8"))

    import librosa
    x, sr = sf.read(a.source, dtype="float32", always_2d=True)
    x = np.ascontiguousarray(x.mean(1))
    x16 = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x.copy()

    print("[truth] RMVPE 基准 ...", flush=True)
    rmvpe = np.asarray(pf.estimate_cover_f0(x16, rvc, device="cuda"), dtype=float)
    if a.f0_from_file:
        target = np.load(a.f0_from_file)
        log, ref_log = [], []
        print("[truth] 从文件加载 F0: %s" % a.f0_from_file, flush=True)
    else:
        target, log = build_truth_curve(x16, 16000, rmvpe, notes)
        ref_log = []
        if a.ref_vocal:
            print("[truth] 参考轨兜底 ...", flush=True)
            target, ref_log = ref_vocal_overlay(target, a.ref_vocal)

    if a.truth_f0_out:
        np.save(a.truth_f0_out, target)
    if a.report:
        json.dump({"source": a.source, "notes": a.notes,
                   "changed_pct": round(100 * float((np.abs(cents(target, rmvpe)) > 100).mean()), 3),
                   "decisions": log, "ref_overlay": ref_log},
                  open(a.report, "w", encoding="utf8"), ensure_ascii=False, indent=2)

    # ---- 整曲一次转换，注入真值曲线 ----
    sys.argv = [sys.argv[0]]
    os.environ["weight_root"] = os.path.join(rvc, "assets", "weights")
    os.environ["index_root"] = os.path.join(rvc, "logs")
    os.environ["rmvpe_root"] = os.path.join(rvc, "assets", "rmvpe")
    os.chdir(rvc)
    sys.path.insert(0, rvc)
    import types
    sys.modules.setdefault("webui", types.ModuleType("webui"))
    from configs.config import Config
    from infer.vc.modules import VC
    vc = VC(Config())
    vc.get_vc(a.model)

    orig_get_f0 = vc.pipeline.get_f0
    pad_frames = vc.pipeline.t_pad // 160
    f0_min = 1127 * np.log(1 + 50 / 700)
    f0_max = 1127 * np.log(1 + 1100 / 700)

    def patched_get_f0(x_in, p_len, f0_up_key, f0_method):
        _, f0bak = orig_get_f0(x_in, p_len, f0_up_key, f0_method)
        inj = f0bak.copy()
        for i in range(p_len):
            k = i - pad_frames
            if 0 <= k < len(target) and target[k] > 0:
                inj[i] = target[k] * (2 ** (f0_up_key / 12))
        fm = 1127 * np.log1p(inj / 700)
        fm[fm > 0] = (fm[fm > 0] - f0_min) * 254 / (f0_max - f0_min) + 1
        fm[fm <= 1] = 1
        fm[fm > 255] = 255
        return np.rint(fm).astype(np.int32), inj.astype(np.float32)

    SR = 44100
    tmp = os.path.join(os.path.dirname(a.out), "_stf_seg.wav")
    sf.write(tmp, x, SR, subtype="FLOAT")
    vc.pipeline.get_f0 = patched_get_f0
    try:
        info, out = vc.vc_single(0, tmp, 0, "rmvpe", "", 0.5, 0, 0.33, 0.33)
    finally:
        vc.pipeline.get_f0 = orig_get_f0
    if out is None or out[0] is None:
        raise SystemExit("[truth] conversion failed: %s" % str(info)[:300])
    sr_out, data = out
    data = np.asarray(data)
    if data.dtype != np.float32:
        data = data.astype(np.float32) / 32768.0
    if sr_out != SR:
        data = librosa.resample(data, orig_sr=int(sr_out), target_sr=SR)
    sf.write(a.out, data, SR, subtype="FLOAT")
    print("[truth] written %s (%.1fs)" % (a.out, len(data) / SR), flush=True)


if __name__ == "__main__":
    main()
