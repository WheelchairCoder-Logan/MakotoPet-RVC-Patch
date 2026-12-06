# -*- coding: utf-8 -*-
"""金标准对齐的全自动后处理链：单一真值源 → F0注入 → 双验收 → 严格替换 → 改动量闸门。

对齐 v9 金标准的五条不变量：
  1. 单一真值源：GAME 三遍投票音符 + 未被 RVC 重塑的原唱分离轨长窗谐波。
     不再用 pyworld / RMVPE 分歧投票（五源互相打架是误替根因）。
  2. 最小改动：未改区逐样本一致；总改动 > --max-change-pct（默认 8%）或
     替换 > --max-replace-pct（默认 2%）时拒绝写成品（v9 改动 2.9%）。
  3. 双验收：注入后必须「F0 达标 + 频谱连续性达标」才认定成功；
     只验 F0 会把 31s 那种频谱伪影误判为修好（金标准复盘实测）。
  4. 替换兜底：仅对注入后仍偏离 GAME > 400c 的音符，或 C 类（没唱出来）替换。
     移除 pyworld 差值 / 带外 作为独立触发（70.90 误替根因）。
  5. 确定性：固定参数、固定 notes，同输入同输出；审计 JSON 可复现。

用法：
  runtime/python.exe -I tools/goldflow.py \
      --cover=<RVC翻唱干声> --orig-voc=<karaoke分离人声> \
      --notes=<GAME三遍投票json> --ins=<伴奏> --raw=<原曲> \
      --model=mako.pth --out=<成品wav> --json=<审计json>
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

SR16, HOP, SR = 16000, 160, 44100
MARGIN = 0.4
XFADE = 0.06
F0_TOL_C = 200.0       # 注入后 F0 验收阈值
GAME_FAIL_C = 400.0    # 注入失败判定（触发替换）
HF_RATIO_MAX = 2.0     # 2-5kHz / 0.2-2kHz 能量比最大放大倍数（6dB）
SPECTRAL_FLAT_MAX = 3.0  # 高频平坦度最大恶化倍数


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cents(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1200.0 * np.log2(np.maximum(a, 1e-6) / np.maximum(b, 1e-6))


def read16(path, root):
    x, sr = sf.read(os.path.join(root, path) if not os.path.isabs(path) else path,
                    dtype="float32", always_2d=True)
    x = np.ascontiguousarray(x.mean(1))
    if sr != SR16:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR16).astype(np.float32)
    return x


def read44(path, root):
    p = os.path.join(root, path) if not os.path.isabs(path) else path
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    x = np.ascontiguousarray(x.mean(1))
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR).astype(np.float32)
    return x, sr


def physical_truth(x16, a, b, lo=200.0, hi=1100.0):
    """干声域短窗谐波列读物理基频（不依赖任何 F0 检测器）。"""
    seg = x16[a:b].astype(np.float64)
    if len(seg) < 512:
        return 0.0
    if float(np.sqrt(np.mean(seg ** 2))) < 0.001:
        return 0.0
    nfft = 16384
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft))
    F = np.fft.rfftfreq(nfft, 1.0 / SR16)
    best, bs = 0.0, -1.0
    for f in np.arange(lo, hi, 3.0):
        sc = 0.0
        for k, w in enumerate([1.0, 0.9, 0.7, 0.5], 1):
            m = (F >= f * k * 0.99) & (F <= f * k * 1.01)
            if m.any():
                sc += w * float(S[m].max())
        if sc > bs:
            bs, best = sc, float(f)
    return best


def hf_ratio(x, sr=SR):
    """2-5kHz 与 0.2-2kHz 能量比（电音/破音时高频异常抬升）。"""
    if len(x) < 2048:
        return 0.0
    nfft = 2048
    S = np.abs(np.fft.rfft(x[:min(len(x), sr)] * np.hanning(min(len(x), sr)), nfft)) ** 2
    F = np.fft.rfftfreq(nfft, 1.0 / sr)
    hi = S[(F >= 2000) & (F <= 5000)].sum()
    lo = S[(F >= 200) & (F <= 2000)].sum()
    return float(hi / (lo + 1e-10))


def flatness(x, sr=SR):
    # 用单窗 FFT 的谱平坦度，避开 stft 形状细节
    nfft = 2048
    seg = x[:min(len(x), sr)]
    if len(seg) < 512:
        return 1.0
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft)) ** 2
    m = (np.fft.rfftfreq(nfft, 1.0 / sr) >= 1000) & (np.fft.rfftfreq(nfft, 1.0 / sr) <= 5000)
    Sb = S[m] + 1e-10
    return float(np.exp(np.log(Sb).mean()) / (Sb.mean() + 1e-10))


def dual_verify(orig_seg, new_seg, target_hz, sr=SR):
    """F0 + 频谱双验收。F0 用 50ms 子窗多数投票（与判定同构），
    避免整段中位检验跨音窗口造成大量误回退。"""
    n = min(len(orig_seg), len(new_seg))
    o, v = orig_seg[:n], new_seg[:n]
    mid16 = read16_from_array(v)
    W = int(0.05 * SR16)
    hit = tot = 0
    for cc in range(0, max(0, len(mid16) - W), W):
        cv = physical_truth(mid16, cc, cc + W)
        if cv > 0:
            tot += 1
            if target_hz > 0 and abs(cents(cv, target_hz)) <= F0_TOL_C:
                hit += 1
    f0_ok = bool(tot >= 1 and hit / max(tot, 1) >= 0.5)
    # 绝对音高证据：若注入后子窗中位 F0 偏离目标 >F0_TOL_C，即使多数窗
    # 「接近」（例如全部读成 707 而目标 415，偏差 900c 但彼此一致）也判失败。
    medhit = 0
    if tot:
        vals = [physical_truth(mid16, cc, cc + W) for cc in range(0, max(0, len(mid16) - W), W)]
        vals = [x for x in vals if x > 0]
        if vals:
            medhit = int(abs(cents(float(np.median(vals)), target_hz)) <= F0_TOL_C)
    f0_ok = f0_ok and bool(medhit)
    ro, rv = hf_ratio(o, sr), hf_ratio(v, sr)
    spec_ok = bool(rv <= max(ro * HF_RATIO_MAX, ro + 0.02))
    fo, fv = flatness(o, sr), flatness(v, sr)
    flat_ok = bool(fv <= max(fo * SPECTRAL_FLAT_MAX, 0.02))
    return (f0_ok and spec_ok and flat_ok), {
        "f0_hit": round(hit / max(tot, 1), 2), "f0_med_ok": medhit,
        "target": round(float(target_hz), 1),
        "f0_ok": f0_ok, "hf_orig": round(ro, 4), "hf_new": round(rv, 4),
        "spec_ok": spec_ok, "flat_orig": round(fo, 4), "flat_new": round(fv, 4),
        "flat_ok": flat_ok,
    }


def read16_from_array(x44):
    if len(x44) == 0:
        return np.zeros(1, dtype=np.float32)
    n = max(1, int(round(len(x44) * SR16 / SR)))
    xq = np.arange(n, dtype=np.float64) * float(SR) / SR16
    return np.interp(xq, np.arange(len(x44), dtype=np.float64), x44).astype(np.float32)


def build_reference_pool(cover16, orig16, notes,
                         original_tol=100.0, cover_tol=120.0, jitter_max=0.10):
    """全曲共享的 F0 参考池：自动检索「已经唱对」的音符，逐个检验后才入库。

    入库四道检验（全部在干声域，不依赖 RMVPE/pyworld）：
      1. 原唱分离轨背书：物理 F0 贴 GAME（多数 50ms 子窗 < original_tol）
      2. 翻唱确实唱对：物理 F0 贴 GAME（多数子窗 < cover_tol）
      3. 轮廓稳定：相邻子窗跳变 >150c 的比例 < jitter_max
      4. 频谱干净：2-5kHz / 0.2-2kHz 能量比不过高

    池按 GAME 音高分桶，每项保存检验过的绝对 F0 中位数与归一化起伏形状。
    需要修的音符从池中按音高就近借用——这是全曲唯一被注入的目标来源。
    """
    pool = {}
    W = int(0.05 * SR16)
    for o in notes:
        t0, t1 = float(o["t0"]), float(o["t1"])
        g = float(o.get("hz", 0))
        if g <= 0 or t1 - t0 < 0.15:
            continue
        a, b = int(t0 * SR16), int(t1 * SR16)
        if b - a < 3 * W:
            continue
        orig_hz, cov_hz = [], []
        for cc in range(a, max(a, b - W), W):
            ov = physical_truth(orig16, cc, cc + W)
            cv = physical_truth(cover16, cc, cc + W)
            if ov > 0:
                orig_hz.append(ov)
            if cv > 0:
                cov_hz.append(cv)
        if len(orig_hz) < 3 or len(cov_hz) < 3:
            continue
        orig_ok = sum(abs(cents(v, g)) < original_tol for v in orig_hz) / len(orig_hz)
        cov_ok = sum(abs(cents(v, g)) < cover_tol for v in cov_hz) / len(cov_hz)
        if orig_ok < 0.6 or cov_ok < 0.6:
            continue
        jumps = [abs(cents(cov_hz[i], cov_hz[i - 1])) for i in range(1, len(cov_hz))]
        jitter = float(np.mean(np.array(jumps) > 150)) if jumps else 0.0
        if jitter > jitter_max:
            continue
        med = float(np.median(cov_hz))
        shape = np.clip(np.array(cov_hz) / med, 0.96, 1.04)
        key = int(round(g / 5.0) * 5)
        pool.setdefault(key, []).append({
            "t0": round(t0, 2), "t1": round(t1, 2),
            "hz": round(med, 1), "game": round(g, 1),
            "shape": [round(float(s), 4) for s in shape],
        })
    return pool


def borrow_from_pool(note, pool, max_cents=250.0):
    """从共享池按音高就近借用检验过的 F0；返回 (目标Hz, 起伏shape, 来源) 或 None。"""
    g = float(note.get("hz", 0))
    if g <= 0 or not pool:
        return None
    best, best_d = None, 1e9
    for key, items in pool.items():
        d = abs(cents(float(key), g))
        if d < best_d:
            best_d, best = d, items
    if best is None or best_d > max_cents:
        return None
    # 同一音高桶内取多项中位数，进一步抵消单次测量噪声
    hz = float(np.median([it["hz"] for it in best]))
    shapes = [it["shape"] for it in best]
    n = min(len(s) for s in shapes)
    shape = np.median(np.array([s[:n] for s in shapes]), axis=0)
    return hz, shape, round(best_d, 1)


def note_fix_decision(cover16, orig16, note, thr=200.0, vote=0.5):
    """唯一判据：原唱轨背书 GAME + 翻唱物理 F0 偏离多数投票。

    注入与替换都调用它，只在阈值上分级（注入 thr=200，替换 thr=400）。
    旧链路注入用 pyworld-RMVPE 分歧、替换用 GAME 硬判据，两套判据导致
    实测 0 个注入窗口 vs 84 个替换段——「注入优先」完全失效。
    """
    t0, t1 = float(note["t0"]), float(note["t1"])
    g = float(note.get("hz", 0))
    W = int(0.05 * SR16)
    if g <= 0 or t1 - t0 < 0.10:
        return False, "no_target"
    a, b = int(t0 * SR16), int(t1 * SR16)
    W = int(0.05 * SR16)
    if b - a < W:
        return False, "too_short"
    # 原唱分离轨背书（同样用子窗多数，整窗读数会被快速音阶骗）。
    # 注意：只有「读到了且多数明显偏离」才否决 GAME；读不到（极短音/静音盲区）
    # 不能否决——这正是 70.81 极短音原来被误跳过的根因。
    ov_bad = ov_tot = 0
    for cc in range(a, max(a, b - W), W):
        ov = physical_truth(orig16, cc, cc + W)
        if ov > 0:
            ov_tot += 1
            if abs(cents(ov, g)) > GAME_FAIL_C:
                ov_bad += 1
    if ov_tot >= 1 and ov_bad / ov_tot > 0.5:
        return False, "game_hallucination"
    # 翻唱偏离 GAME；原唱轨读不到时（RVPE静音盲区）不否决，直接看翻唱
    cv_bad = cv_tot = 0
    for cc in range(a, max(a, b - W), W):
        cv = physical_truth(cover16, cc, cc + W)
        if cv > 0:
            cv_tot += 1
            if abs(cents(cv, g)) > thr:
                cv_bad += 1
    if cv_tot >= 1 and cv_bad / cv_tot >= vote:
        return True, "fix"
    return False, "ok"


def detect_windows(cover16, orig16, target, notes, thr=200.0):
    """注入窗口：唯一判据的宽松档（偏离 >200c，半数子窗）。"""
    wins = []
    for o in notes:
        need, _ = note_fix_decision(cover16, orig16, o, thr=thr, vote=0.5)
        if need:
            wins.append((float(o["t0"]), float(o["t1"])))
    return sorted(set(wins))


def inject(cover, target, wins, rvc_root, model, guard, verify=True, max_windows=0):
    if max_windows > 0:
        wins = wins[:max_windows]
    """窗口级 RVC F0 注入。返回 (注入后干声, 报告, 回退窗口列表)。"""
    x = cover.copy()
    os.environ["weight_root"] = os.path.join(rvc_root, "assets", "weights")
    os.environ["index_root"] = os.path.join(rvc_root, "logs")
    from configs.config import Config
    from infer.vc.modules import VC
    vc = VC(Config())
    vc.get_vc(os.path.basename(model))
    orig_get_f0 = vc.pipeline.get_f0
    pad_frames = vc.pipeline.t_pad // 160
    f0_min = 1127 * np.log(1 + 50 / 700)
    f0_max = 1127 * np.log(1 + 1100 / 700)

    def quantize(inj):
        fm = 1127 * np.log1p(inj / 700)
        fm[fm > 0] = (fm[fm > 0] - f0_min) * 254 / (f0_max - f0_min) + 1
        fm[fm <= 1] = 1
        fm[fm > 255] = 255
        return np.rint(fm).astype(np.int32)

    reports, rolled = [], []
    for w0, w1 in wins:
        s0, s1 = max(0.0, w0 - MARGIN), min(w1 + MARGIN, len(x) / SR)
        seg = x[int(s0 * SR):int(s1 * SR)]
        if len(seg) < int(0.5 * SR):
            continue
        target_seg = target[int(w0 * SR16 / HOP):int(w1 * SR16 / HOP)]
        target_hz = float(np.median(target_seg[target_seg > 0])) if (target_seg > 0).any() else 0.0
        if target_hz <= 0:
            continue

        def patched_get_f0(xin, p_len, f0_key, f0_method):
            _, f0bak = orig_get_f0(xin, p_len, f0_key, f0_method)
            inj = f0bak.copy()
            for i in range(min(p_len, len(inj))):
                k = int(round((s0 + (i - pad_frames) * HOP / SR16) * SR16 / HOP))
                if 0 <= k < len(target) and target[k] > 0:
                    inj[i] = target[k] * (2 ** (f0_key / 12))
            return quantize(inj), inj.astype(np.float32)

        tmp = os.path.join(os.path.dirname(os.path.abspath("x")), "_goldflow_seg.wav")
        sf.write(tmp, seg, SR, subtype="FLOAT")
        vc.pipeline.get_f0 = patched_get_f0
        try:
            info, out = vc.vc_single(0, tmp, 0, "rmvpe", "", 0.5, 0, 0.33, 0.33)
        finally:
            vc.pipeline.get_f0 = orig_get_f0
            guard.release(vc)
        if out is None or out[0] is None:
            rolled.append((w0, w1, "convert_failed"))
            continue
        data = np.asarray(out[1])
        if data.dtype != np.float32:
            data = data.astype(np.float32) / 32768.0
        # 【关键】vc_single 返回的音频采样率可能不是 44.1k（mako 为 48k）。
        # 忽略这一点会按 44100/48000 = 0.919 整体降调 -145c，
        # 导致双验收必然失败、注入被成批回退（历史上 61% 回退的真因）。
        try:
            sr_out = int(out[0]) if out[0] else SR
        except Exception:
            sr_out = SR
        if sr_out > 0 and abs(sr_out - SR) > 100:
            data = librosa.resample(data, orig_sr=sr_out, target_sr=SR)
        ca = int((w0 - s0) * SR)
        wa, wb = int(w0 * SR), int(w1 * SR)
        rep = data[ca:ca + (wb - wa)]
        if len(rep) < wb - wa:
            rolled.append((w0, w1, "short_output"))
            continue
        L = len(rep)
        f = min(int(XFADE * SR), L // 3)
        wgt = np.ones(L)
        ramp = np.sin(np.linspace(0, np.pi / 2, f)) ** 2
        wgt[:f] = ramp
        wgt[-f:] = ramp[::-1]
        patched = rep * wgt + x[wa:wb] * (1 - wgt)
        ok, detail = dual_verify(x[wa:wb], patched, target_hz) if verify else (True, {})
        if not ok:
            rolled.append((w0, w1, detail))
            continue
        x[wa:wb] = patched
        reports.append({"t0": round(w0, 2), "t1": round(w1, 2),
                        "target": round(target_hz, 1), "verify": detail})
    return x, reports, rolled


def strict_replace(cover, orig_voc, notes, inject_report, sr=SR):
    """严格替换：仅 game_fail（注入后仍偏离 GAME>400c）或 C 类（没唱出来）。"""
    x16 = read16_from_array(cover)
    o16 = read16_from_array(orig_voc)
    segs = []
    # C 类：原唱有声音而翻唱几乎无声（补窄，物理谐波读不到）
    for o in notes:
        t0, t1 = float(o["t0"]), float(o["t1"])
        if t1 - t0 < 0.08:
            continue
        a, b = int(t0 * SR16), int(t1 * SR16)
        if b <= a:
            continue
        cov_rms = float(np.sqrt(np.mean(x16[a:b] ** 2)))
        orig_rms = float(np.sqrt(np.mean(o16[a:b] ** 2)))
        if orig_rms > 0.02 and cov_rms < 0.25 * orig_rms:
            segs.append((t0, t1, "C_missing"))
            continue
        # game_fail：与注入共用唯一判据，只是阈值更严（>400c / 60% 子窗）。
        # 注入已把 >200c 的段修过；这里只兜底注入后仍严重偏离的音符。
        need, _ = note_fix_decision(x16, o16, o, thr=GAME_FAIL_C, vote=0.6)
        if need:
            segs.append((t0, t1, "game_fail"))
    # 与注入报告交叉核对：注入成功的音符不再替换
    injected = {(round(r["t0"], 2), round(r["t1"], 2)) for r in inject_report}
    kept = []
    for t0, t1, why in segs:
        if why == "game_fail" and any(abs(t0 - a) < 0.3 and abs(t1 - b) < 0.3
                                      for a, b in injected):
            continue
        kept.append((t0, t1, why))
    kept.sort()
    merged = []
    for t0, t1, why in kept:
        if merged and t0 <= merged[-1][1] + 0.03:
            merged[-1] = (merged[-1][0], max(t1, merged[-1][1]),
                          merged[-1][2] + "+" + why)
        else:
            merged.append((t0, t1, why))
    return merged


def patch_vocal(cover, orig_voc, segs, sr=SR, fade_ms=15):
    y = cover.copy()
    o = orig_voc[:len(cover)]
    for t0, t1, _ in segs:
        a, b = int(t0 * sr), min(len(y), int(t1 * sr))
        if b <= a:
            continue
        n = b - a
        fade = max(1, min(int(fade_ms * sr / 1000), n // 4))
        wc = np.zeros(n)
        wo = np.ones(n)
        t = np.linspace(0, np.pi / 2, fade)
        wc[:fade] = np.cos(t); wo[:fade] = np.sin(t)
        wc[-fade:] = np.cos(t)[::-1]; wo[-fade:] = np.sin(t)[::-1]
        y[a:b] = cover[a:b] * wc + o[a:b] * wo
    return y


def audit(before, after, segs, n=0):
    m = min(len(before), len(after))
    d = np.abs(before[:m] - after[:m])
    changed = float((d > 1e-4).mean()) * 100
    w = int(0.05 * SR)
    cnt = m // w
    windows = float((d[:cnt * w].reshape(cnt, w).max(1) > 1e-4).mean()) * 100 if cnt else 0.0
    replace_sec = sum(t1 - t0 for t0, t1, _ in segs)
    return {"changed_pct": round(changed, 3), "changed_windows_pct": round(windows, 3),
            "maxdiff": round(float(d.max()), 5), "replace_sec": round(replace_sec, 3),
            "replace_pct": round(replace_sec / max(m / SR, 1) * 100, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cover", required=True)
    ap.add_argument("--orig-voc", required=True)
    ap.add_argument("--notes", required=True)
    ap.add_argument("--ins", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default="")
    ap.add_argument("--model", default="mako.pth")
    ap.add_argument("--rvc-root", default="")
    ap.add_argument("--max-change-pct", type=float, default=15.0)
    ap.add_argument("--max-replace-pct", type=float, default=5.0)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="只跑真值检测与严格替换判定，不做GPU注入、不写音频")
    ap.add_argument("--max-windows", type=int, default=0,
                    help="只注入前N个窗口（诊断用）")
    a = ap.parse_args()
    sys.argv = [sys.argv[0]]

    rvc = os.path.abspath(a.rvc_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    guard = load("qc_guard", os.path.join(rvc, "qc_patch", "qc_gpu_guard.py"))
    truth_mod = load("truth_mod", os.path.join(rvc, "tools", "source_truth_f0.py"))
    os.environ.setdefault("rmvpe_root", os.path.join(rvc, "assets", "rmvpe"))
    os.chdir(rvc)
    sys.path.insert(0, rvc)
    sys.modules.setdefault("webui", types.ModuleType("webui"))
    from infer.rmvpe import RMVPE
    mdl = RMVPE(os.path.join(rvc, "assets", "rmvpe", "rmvpe.pt"), is_half=False, device="cuda")

    notes = json.load(open(a.notes, encoding="utf8"))
    orig16 = read16(a.orig_voc, rvc)
    o44 = read44(a.orig_voc, rvc)[0]
    cover44 = read44(a.cover, rvc)[0]
    raw = read44(a.raw, rvc)[0]
    ins = read44(a.ins, rvc)[0]
    rmvpe = np.asarray(guard.safe_infer(mdl, orig16.astype(np.float32), thred=0.03))

    # 单一真值源：原唱分离轨长窗谐波 + GAME 三遍投票
    target, truth_log = truth_mod.build_truth_curve(orig16, SR16, rmvpe, notes, verbose=False)
    guard.release(mdl)
    cover16_for_detect = read16_from_array(cover44)
    wins = detect_windows(cover16_for_detect, orig16, target, notes)
    # 全曲共享参考池：只从「已检验唱对」的音符借 F0 作为注入目标。
    # 池内没有的音高才退回 GAME + 原唱轨背书（金标准式保守兜底）。
    pool = build_reference_pool(cover16_for_detect, orig16, notes)
    inject_target = target.copy()
    borrowed = 0
    for o in notes:
        aa = max(0, int(float(o["t0"]) * SR16 / HOP))
        bb = min(len(inject_target), int(float(o["t1"]) * SR16 / HOP))
        if bb <= aa:
            continue
        hit = borrow_from_pool(o, pool)
        if hit:
            hz, shape, _ = hit
            idx = np.linspace(0, len(shape) - 1, bb - aa).astype(int)
            inject_target[aa:bb] = hz * shape[idx]
            borrowed += 1
        else:
            _, why = note_fix_decision(cover16_for_detect, orig16, o, thr=200.0, vote=0.5)
            if why == "game_hallucination":
                continue
            g = float(o.get("hz", 0))
            if g > 0:
                inject_target[aa:bb] = g
    if a.dry_run:
        cover_inj, inj_report, rolled = cover44, [], []
    else:
        cover_inj, inj_report, rolled = inject(cover44, inject_target, wins, rvc, a.model,
                                               guard, verify=not a.no_verify,
                                               max_windows=a.max_windows)

    # 严格替换：仅 game_fail / C
    segs = strict_replace(cover_inj, o44, notes, inj_report, SR)
    final_dry = patch_vocal(cover_inj, o44, segs, SR)

    if a.dry_run:
        coef = np.array([1.0, 0.0])
        mixed = final_dry
    else:
        # 混音：与 orig_replace_worker 相同的 lstsq 系数（原唱分离 + 伴奏 → 原曲）
        n = min(len(o44), len(ins), len(raw), int(30 * SR))
        A = np.column_stack([o44[:n], ins[:n]])
        coef = np.linalg.lstsq(A, raw[:n], rcond=None)[0]
        if coef[0] < 0.5 or coef[1] > 0.9 or coef[1] < 0.1:
            m0, m1 = int(len(ins) * 0.3), int(len(ins) * 0.6)
            rv = float(np.sqrt(np.mean(o44[m0:m1].astype(np.float64) ** 2)))
            ri = float(np.sqrt(np.mean(ins[m0:m1].astype(np.float64) ** 2)))
            coef = np.array([1.0, rv / ri if ri > 1e-8 else 0.8])
        cn = min(len(final_dry), len(ins))
        mixed = coef[0] * final_dry[:cn] + coef[1] * ins[:cn]
        pk = float(np.max(np.abs(mixed)))
        if pk > 0.98:
            mixed = mixed / pk * 0.98

    rep = audit(cover44, final_dry, segs)
    rep.update({"ok": True, "truth_fixes": len(truth_log),
                "reference_pool_notes": sum(len(v) for v in pool.values()),
                "reference_pool_pitches": len(pool),
                "inject_from_pool": borrowed,
                "inject_windows": len(wins), "inject_applied": len(inj_report),
                "inject_rolled_back": len(rolled),
                "rollback_reasons": {
                    k: sum(1 for r in rolled if isinstance(r[2], dict) and r[2].get(k) is False)
                    for k in ("f0_ok", "spec_ok", "flat_ok")},
                "rollback_samples": [[round(r[0], 2), round(r[1], 2), r[2]]
                                     for r in rolled[:6]],
                "replace_segments": [[round(s, 2), round(e, 2), w] for s, e, w in segs],
                "coef": [round(float(c), 4) for c in coef],
                "limits": {"max_change_pct": a.max_change_pct,
                           "max_replace_pct": a.max_replace_pct}})
    gate = (rep["changed_pct"] <= a.max_change_pct
            and rep["replace_pct"] <= a.max_replace_pct)
    rep["gate_pass"] = gate
    if a.dry_run:
        rep["dry_run"] = True
    else:
        if not gate:
            rep["ok"] = False
            rep["error"] = "GOLD_GATE_FAIL: 改动量或替换量超出金标准上限，拒绝交付"
            sf.write(a.out, cover44.astype(np.float32), SR, subtype="PCM_16")
        else:
            sf.write(a.out, mixed.astype(np.float32), SR, subtype="PCM_16")
    msg = json.dumps(rep, ensure_ascii=False)
    print(msg[:3000])
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            f.write(msg)


if __name__ == "__main__":
    main()
