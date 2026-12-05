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

    if verbose:
        fixes = [x for x in log if x["action"] == "fix_43"]
        print("[truth] GAME 幻觉(不动) %d 段, 4:3 误读(修) %d 段"
              % (len(log) - len(fixes), len(fixes)), flush=True)
        for x in fixes:
            print("  修 %.2f-%.2f: RMVPE %.0f -> 真值 %.0f (%+.0fc, GAME %.0f)"
                  % (x["t0"], x["t1"], x["rmvpe"], x["truth"], x["cents"],
                     x["game"]), flush=True)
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
    target, log = build_truth_curve(x16, 16000, rmvpe, notes)

    if a.truth_f0_out:
        np.save(a.truth_f0_out, target)
    if a.report:
        json.dump({"source": a.source, "notes": a.notes,
                   "changed_pct": round(100 * float((np.abs(cents(target, rmvpe)) > 100).mean()), 3),
                   "decisions": log},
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
