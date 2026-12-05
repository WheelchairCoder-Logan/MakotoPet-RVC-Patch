# -*- coding: utf-8 -*-
"""QC 自动补丁：自动检测 4:3 误读窗口 + pyworld 目标 F0 重转换。

用户要求：QC 补丁做成自动工具，自动检索匹配，不需要手工配 songs.json 窗口。

原理（相对 qc_f0patch 的改进）：
  旧 consensus = RMVPE ∩ pyworld 一致帧，在 4:3 盲区把唯一读对的 pyworld
  帧丢掉了（RMVPE 读 394、pyworld 读 658，差 870c > 100c 阈值 → 共识为 0）。
  实测 pyworld 在 4:3 段读对（106.6→658 vs GAME 620、107.3→445 vs GAME 459、
  71.6→468 vs GAME 463）。

  新判据：
  1. 自动检测：pyworld 有效且 pyworld - RMVPE > 250c 的连续段（>0.15s）
     = 4:3 误读窗口。实测 BadApple 检出 23 段 / 4.2s，无误报。
  2. 目标 F0：窗口内优先用 pyworld（读对的帧）；pyworld 为 0 的帧用缺口
     内插 / GAME 目标兜底。
  3. 只重转换这些窗口（两侧 MARGIN 余量），交叉淡化拼回，其余逐样本不变。

用法:
  runtime/python.exe -I tools/qc_auto.py \
      --orig-voc 原唱分离轨.wav --cover 翻唱干声.wav \
      --out 修正后干声.wav --model mako.pth --rvc-root RVC目录
"""
import argparse
import importlib.util
import json
import os
import sys
import types

os.environ["RVC_CUDA_GRAPH"] = "0"
import numpy as np
import soundfile as sf
import librosa
import pyworld

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR16, HOP, SR = 16000, 160, 44100
MARGIN = 0.4          # 重转换窗口两侧余量（秒）
XFADE = 0.06          # 拼回交叉淡化（秒）
DIV_TH = 250.0        # pyworld - RMVPE 分歧阈值（cents）
MIN_LEN = 15          # 窗口最短帧数（0.15s）
MERGE_GAP = 10        # 相邻窗口合并间距（帧）


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cents_vec(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1200.0 * np.log2(np.maximum(a, 1e-6) / np.maximum(b, 1e-6))


def detect_jitter_windows(rmvpe, notes, rms=None, min_len=15, jitter_th=0.12, sub_win=0.15):
    """第二类问题：GAME 音符内 RMVPE 逐帧抖动（鸟之诗 31s）。

    pyworld 分歧检测抓不到这类——抖动是来回跳，不是稳定的 pyworld>RMVPE。
    做法：每颗 GAME 音符切 0.25s 子窗，相邻帧差 >150c 占比 >15% 的子窗
    = 抖动窗口，用 GAME 目标（结构稳定）作为 F0 注入目标。
    """
    wins = []
    if not notes:
        return wins
    nfr_sub = max(3, int(sub_win * SR16 / HOP))
    for o in notes:
        t0, t1 = float(o["t0"]), float(o["t1"])
        a, b = int(t0 * SR16 / HOP), int(t1 * SR16 / HOP)
        if b - a < nfr_sub:
            continue
        # 盲区判据: RMVPE 有效帧<30% 但音符实际有声音 -> 原唱没被 RMVPE 读出,
        # 这类音符抖动检测完全抓不到(RMVPE=0 无从算跳变), 必须靠 GAME 目标注入.
        # 实测 BadApple 70.81-70.98 GAME415 却被唱成654Hz, RMVPE有效0%.
        seg_all = rmvpe[a:b]
        if rms is not None and len(seg_all) >= 5:
            frac = float((seg_all > 0).mean())
            rms_seg = rms[a:b]
            rms_seg = rms_seg[rms_seg > 0]
            if frac < 0.30 and len(rms_seg) and float(np.median(rms_seg)) > 0.008:
                wins.append((t0, t1, float(o["hz"])))
                continue
        nsub = int(np.ceil((b - a) / nfr_sub))
        edges = np.linspace(a, b, nsub + 1).astype(int)
        for si in range(nsub):
            s, e = edges[si], edges[si + 1]
            seg = rmvpe[s:e]
            if len(seg) < 5:
                continue
            valid = seg[seg > 0]
            if len(valid) < 4:
                continue
            d = np.abs(cents_vec(valid[1:], valid[:-1]))
            jitter = float(np.mean(d > 150))
            if jitter >= jitter_th:
                # 一旦子窗抖动, 注入整颗 GAME 音符: 子窗边界常切在错帧中间
                # (鸟之诗31s错帧31.40/31.60在命中子窗31.41-31.58之外),
                # 用完整音符边界覆盖才能救到全部错帧.
                wins.append((t0, t1, float(o["hz"])))
    # 去重(同一颗音符可能多次命中)
    return sorted(set(wins))


def detect_windows(rmvpe, pw, div_th=DIV_TH, min_len=MIN_LEN, merge_gap=MERGE_GAP):
    """pyworld 高于 RMVPE >div_th 的连续段 = 4:3 误读窗口。"""
    both = (rmvpe > 0) & (pw > 0)
    c = np.zeros(len(rmvpe))
    c[both] = cents_vec(pw[both], rmvpe[both])
    bad = both & (c > div_th)
    segs, i = [], 0
    while i < len(bad):
        if not bad[i]:
            i += 1
            continue
        j = i
        while j < len(bad) and bad[j]:
            j += 1
        if j - i >= min_len:
            segs.append([i, j])
        i = j
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] <= merge_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s * HOP / SR16, e * HOP / SR16) for s, e in merged]


def build_target(rmvpe, pw, w0, w1, notes=None):
    """窗口内目标 F0：pyworld 帧优先，缺口用中值内插，GAME 兜底。"""
    a, b = int(w0 * SR16 / HOP), int(w1 * SR16 / HOP)
    a, b = max(0, a), min(len(pw), b)
    seg = pw[a:b].copy()
    good = seg > 0
    if good.any():
        med = float(np.median(seg[good]))
        # 缺口用邻近中值填（不跨窗口）
        idx = np.arange(len(seg))
        seg[~good] = np.interp(idx[~good], idx[good], seg[good])
        # 异常尖峰（偏离中值 >200c）拉回中值（快速音阶谐波误读）
        dev = np.abs(cents_vec(seg, med))
        seg[dev > 200] = med
    elif notes:
        for o in notes:
            if o["t1"] < w0 or o["t0"] > w1:
                continue
            seg[:] = float(o["hz"])
            break
    return seg, a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig-voc", required=True, help="原唱分离轨（pyworld/RMVPE 检测源）")
    ap.add_argument("--cover", required=True, help="翻唱干声（被修正的轨）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--notes", default="", help="可选 GAME 音符 json（pyworld 无帧时兜底）")
    ap.add_argument("--model", default="mako.pth")
    ap.add_argument("--rvc-root", default=HERE)
    ap.add_argument("--report", default="")
    ap.add_argument("--min-len", type=float, default=0.15)
    a = ap.parse_args()
    sys.argv = [sys.argv[0]]   # RVC 内部模块会解析 argv，清空避免冲突

    rvc = os.path.abspath(a.rvc_root)
    # 复用 qc_f0patch 的 gpu guard
    sys.path.insert(0, os.path.join(rvc, "qc_patch"))
    guard = load("qc_guard", os.path.join(rvc, "qc_patch", "qc_gpu_guard.py"))
    safe_infer, release = guard.safe_infer, guard.release

    os.environ.setdefault("rmvpe_root", os.path.join(rvc, "assets", "rmvpe"))
    os.chdir(rvc)
    sys.path.insert(0, rvc)
    sys.modules.setdefault("webui", types.ModuleType("webui"))
    from infer.rmvpe import RMVPE
    mdl = RMVPE(os.path.join(rvc, "assets", "rmvpe", "rmvpe.pt"),
                is_half=False, device="cuda")

    def rd16(p):
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        x = x.mean(1)
        return librosa.resample(x, orig_sr=sr, target_sr=SR16) if sr != SR16 else x

    ov = rd16(a.orig_voc)
    print("[qc_auto] RMVPE ...", flush=True)
    rm = np.asarray(safe_infer(mdl, ov.astype(np.float32), thred=0.03))
    print("[qc_auto] pyworld ...", flush=True)
    pw, _ = pyworld.harvest(ov.astype(np.float64), SR16, f0_floor=60, f0_ceil=800,
                            frame_period=HOP / SR16 * 1000)
    pw = np.asarray(pw[:len(rm)])
    release(mdl)

    notes = json.load(open(a.notes, encoding="utf8")) if a.notes and os.path.isfile(a.notes) else None

    # 两类问题窗口
    wins43 = detect_windows(rm, pw, min_len=int(a.min_len * SR16 / HOP))
    # 能量轨: 供"RMVPE静音但有声音"盲区判定
    import librosa as _lb
    rms_env = _lb.feature.rms(y=ov, frame_length=1024, hop_length=HOP).squeeze()
    rms_env = np.asarray(rms_env[:len(rm)])
    winsjit = detect_jitter_windows(rm, notes, rms=rms_env) if notes else []
    print("[qc_auto] 4:3 误读窗口 %d 个, 音符内抖动窗口 %d 个"
          % (len(wins43), len(winsjit)), flush=True)

    # 整曲目标数组：4:3 窗口用 pyworld 真值，抖动窗口用 GAME 稳定目标
    target_all = np.zeros(len(pw))
    all_wins = []
    for w0, w1 in wins43:
        seg_t, a16, b16 = build_target(rm, pw, w0, w1, notes)
        target_all[a16:b16] = seg_t
        all_wins.append((w0, w1))
    for w0, w1, game_hz in winsjit:
        a16, b16 = int(w0 * SR16 / HOP), int(w1 * SR16 / HOP)
        # 抖动窗口无条件用 GAME 稳定目标：抖动处 pyworld 常常也为 0
        # （鸟之诗 31.4-31.6 pyworld 无帧），依赖它会导致注入目标为空、修不动。
        target_all[a16:b16] = game_hz
        all_wins.append((w0, w1))

    # GAME 硬约束：注入目标不许偏离 GAME 音符 >200c。
    # 快速音阶处 pyworld 会跳到高次谐波(实测 BadApple 85.78s 读 898 而 GAME 490),
    # 直接注入会把本来对的音频改坏——这正是用户听到的高频错点。
    # GAME 三遍投票比单窗 pyworld 稳, 用它 clamp.
    if notes:
        clamped = 0
        for k in range(len(target_all)):
            tv = target_all[k]
            if tv <= 0:
                continue
            t = k * HOP / SR16
            for o in notes:
                if o["t0"] <= t <= o["t1"] and o["hz"] > 0 and (o["t1"] - o["t0"]) <= 0.8:
                    if abs(cents_vec(np.array([tv]), np.array([o["hz"]]))[0]) > 200:
                        target_all[k] = o["hz"]
                        clamped += 1
                    break
        print("[qc_auto] GAME 约束夹紧 %d 帧" % clamped, flush=True)

    def _quantize(inj):
        fm = 1127 * np.log1p(inj / 700)
        fm[fm > 0] = (fm[fm > 0] - f0_min) * 254 / (f0_max - f0_min) + 1
        fm[fm <= 1] = 1
        fm[fm > 255] = 255
        return np.rint(fm).astype(np.int32)

    # 读翻唱干声
    x, sr = sf.read(a.cover, dtype="float32", always_2d=True)
    x = np.ascontiguousarray(x.mean(1))
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)

    # 加载 RVC 声码器
    os.environ["weight_root"] = os.path.join(rvc, "assets", "weights")
    os.environ["index_root"] = os.path.join(rvc, "logs")
    from configs.config import Config
    from infer.vc.modules import VC
    vc = VC(Config())
    vc.get_vc(os.path.basename(a.model))
    orig_get_f0 = vc.pipeline.get_f0
    pad_frames = vc.pipeline.t_pad // 160
    f0_min = 1127 * np.log(1 + 50 / 700)
    f0_max = 1127 * np.log(1 + 1100 / 700)

    reports = []
    for w0, w1 in all_wins:
        a16, b16 = int(w0 * SR16 / HOP), int(w1 * SR16 / HOP)
        target = target_all[a16:b16]
        if not (target > 0).any():
            continue
        s0, s1 = max(0.0, w0 - MARGIN), min(w1 + MARGIN, len(x) / SR)
        seg = x[int(s0 * SR):int(s1 * SR)]
        if len(seg) < int(0.5 * SR):
            continue

        inj_count = [0]

        def patched_get_f0(xin, p_len, f0_key, f0_method):
            _, f0bak = orig_get_f0(xin, p_len, f0_key, f0_method)
            inj = f0bak.copy()
            for i in range(min(p_len, len(inj))):
                j = i - pad_frames
                t_abs = s0 + j * HOP / SR16       # 绝对时间（整曲时间轴）
                k = int(round(t_abs * SR16 / HOP))  # 整曲帧号
                if 0 <= k < len(target_all) and target_all[k] > 0:
                    inj[i] = target_all[k] * (2 ** (f0_key / 12))
                    inj_count[0] += 1
            return _quantize(inj), inj.astype(np.float32)

        tmp = os.path.join(os.path.dirname(a.out), "_qc_auto_seg.wav")
        sf.write(tmp, seg, SR, subtype="FLOAT")
        vc.pipeline.get_f0 = patched_get_f0
        try:
            info, out = vc.vc_single(0, tmp, 0, "rmvpe", "", 0.5, 0, 0.33, 0.33)
        finally:
            vc.pipeline.get_f0 = orig_get_f0
            release(vc)
        if out is None or out[0] is None:
            print("[qc_auto] 窗口 %.2f-%.2f 重转换失败: %s" % (w0, w1, str(info)[:120]), flush=True)
            continue
        sr_out, data = out
        data = np.asarray(data)
        if data.dtype != np.float32:
            data = data.astype(np.float32) / 32768.0
        if sr_out != SR:
            data = librosa.resample(data, orig_sr=int(sr_out), target_sr=SR)
        # 交叉淡化拼回
        wa, wb = int(w0 * SR), int(w1 * SR)
        ca = int((w0 - s0) * SR)
        rep = data[ca:ca + (wb - wa)]
        if len(rep) < wb - wa:
            continue
        L = len(rep)
        f = min(int(XFADE * SR), L // 3)
        wgt = np.ones(L)
        ramp = np.sin(np.linspace(0, np.pi / 2, f)) ** 2
        wgt[:f] = ramp
        wgt[-f:] = ramp[::-1]
        x[wa:wb] = rep * wgt + x[wa:wb] * (1 - wgt)
        reports.append({"t0": round(w0, 2), "t1": round(w1, 2),
                        "median_pyworld": round(float(np.median(target[target > 0])), 1)})
        print("[qc_auto] 修正 %.2f-%.2fs 目标中位 %.0fHz"
              % (w0, w1, float(np.median(target[target > 0]))), flush=True)

    sf.write(a.out, x, SR, subtype="FLOAT")
    print("[qc_auto] written %s (%.1fs)" % (a.out, len(x) / SR), flush=True)
    if a.report:
        json.dump({"windows": reports, "total_sec": round(sum(w["t1"] - w["t0"] for w in reports), 2)},
                  open(a.report, "w", encoding="utf8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
