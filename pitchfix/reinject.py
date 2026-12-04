# -*- coding: utf-8 -*-
"""亚谐波跌落段的泛化根治：原唱共识 F0 注入 + RVC 重转换。

窗口由纯物理判据确定（翻唱 F0 vs 原唱 F0 的连续跌落），不依赖 GAME
随机采样，同一输入永远得到同一窗口。

显存安全：所有窗口在一次 vc_single 里完成注入，整段只转换一次，
显存占用等于一次普通翻唱，与窗口数量无关（早期逐段转换会因多次
vc_single 累积显存导致 OOM / 系统重启）。
"""
import os
import sys
import types
import numpy as np

SR = 44100
SR16 = 16000
HOP = 160


def _rd(path, sr=SR):
    import soundfile as sf
    import librosa
    x, s = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(1)
    if s != sr:
        x = librosa.resample(x, orig_sr=s, target_sr=sr)
    return np.asarray(x, dtype=np.float32)


def _consensus_f0(orig16, rmvpe_model):
    import pyworld
    fo_r = np.asarray(rmvpe_model.infer_from_audio(orig16, thred=0.03))
    o64 = np.ascontiguousarray(orig16.astype(np.float64))
    fo_p, _ = pyworld.harvest(o64, SR16, f0_floor=60, f0_ceil=800,
                              frame_period=HOP / SR16 * 1000)
    fo_p = np.asarray(fo_p[:len(fo_r)])
    both = (fo_r > 0) & (fo_p > 0)
    c = np.zeros(len(fo_r))
    c[both] = 1200 * np.log2(fo_r[both] / fo_p[both])
    agree = both & (np.abs(c) < 100)
    tgt = np.where(agree, np.sqrt(np.maximum(fo_r, 1) * np.maximum(fo_p, 1)), 0.0)
    sm = tgt.copy()
    i = 0
    while i < len(sm):
        if sm[i] <= 0:
            i += 1
            continue
        j = i
        while j < len(sm) and sm[j] > 0:
            j += 1
        if j - i >= 5:
            seg = sm[i:j]
            sm[i:j] = np.median(np.lib.stride_tricks.sliding_window_view(
                np.pad(seg, 2, mode='edge'), 5), axis=1)
        i = j
    return sm


def _cents(a, b):
    with np.errstate(divide='ignore', invalid='ignore'):
        return 1200 * np.log2(a / b)


def find_windows_physical(cover_path, orig_path, rvc_root,
                          min_frames=5, lo_cents=-900, hi_cents=-300,
                          ref_margin=0.8, max_windows=24):
    """纯物理判据找需重注入的亚谐波跌落段，不依赖 GAME 音符集。

    翻唱 F0 与原唱 F0 都有效时逐帧算偏差；翻唱相对原唱连续
    lo~hi cents（-900~-300）跌落 >=min_frames 帧即判为需重注入。
    原唱参照用窗口周边中位 F0，避免原唱自身偶发误读帧造成假参照。

    确定性：同一输入永远得到同一窗口，不受 GAME 采样随机影响。
    """
    import importlib.util
    core_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pitchfix.py')
    spec = importlib.util.spec_from_file_location('pitchfix_core_phys', core_path)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)

    fc = np.asarray(core.estimate_cover_f0(_rd(cover_path, SR16), rvc_root,
                                           device='cuda', chunk_sec=0))
    fo = np.asarray(core.estimate_cover_f0(_rd(orig_path, SR16), rvc_root,
                                           device='cuda', chunk_sec=0))
    n = min(len(fc), len(fo))
    fc, fo = fc[:n], fo[:n]

    dev = np.zeros(n)
    fo_ref = np.zeros(n)
    margin = max(30, int(ref_margin * 100))
    for i in range(n):
        if fc[i] <= 0:
            continue
        a, b = max(0, i - margin), min(n, i + margin + 1)
        u = fo[a:b]
        u = u[u > 0]
        if u.size < 3:
            continue
        ref = float(np.median(u))
        fo_ref[i] = ref
        dev[i] = _cents(fc[i], ref)

    bad = (fc > 0) & (fo_ref > 0) & (dev >= lo_cents) & (dev <= hi_cents)
    runs = []
    i = 0
    while i < n:
        if not bad[i]:
            i += 1
            continue
        j = i
        while j < n and bad[j]:
            j += 1
        if j - i >= min_frames:
            runs.append((round(i * 0.01, 3), round(j * 0.01, 3),
                         float(np.median(dev[i:j]))))
        i = j

    runs.sort()
    merged = []
    for s, e, d in runs:
        if merged and s - merged[-1][1] < 0.2:
            merged[-1][1] = max(merged[-1][1], e)
            merged[-1][2] = min(merged[-1][2], d)
        else:
            merged.append([s, e, d])
    wins = [(s, e) for s, e, d in merged if e - s >= 0.04]
    if len(wins) > max_windows:
        wins = wins[:max_windows]
    return wins


def find_windows(cover_path, notes, rvc_root, pitch_tol=60.0):
    """(兼容旧调用) 基于 GAME 音符的窗口检测；新流程用物理判据。"""
    import importlib.util
    core_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pitchfix.py')
    spec = importlib.util.spec_from_file_location('pitchfix_core_local', core_path)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    x16 = _rd(cover_path, SR16)
    f0 = np.asarray(core.estimate_cover_f0(x16, rvc_root, device='cuda', chunk_sec=0))
    wins = []
    for o in notes:
        t0, t1, hz = o['t0'], o['t1'], o['hz']
        if t1 - t0 < 0.12:
            continue
        a, b = int(round(t0 * 100)), min(int(round(t1 * 100)), len(f0))
        raw = f0[a:b]
        v = raw[raw > 0]
        if len(v) < 3:
            continue
        cv = float(np.median(v))
        c = float(core.cents(cv, hz))
        cf = c - 1200 * np.round(c / 1200)
        if abs(cf) >= pitch_tol:
            continue
        for i, j in core.find_subharmonic_dips(raw, hz):
            wins.append((round(t0 + i * 0.01, 3), round(t0 + j * 0.01, 3)))
    wins.sort()
    merged = []
    for s, e in wins:
        if merged and s - merged[-1][1] < 0.4:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def _merge_segments(windows, min_len=1.5, merge_gap=1.0):
    """把近邻窗口合并成足够长的段。

    每段至少 min_len 秒（配合 pad 后 RVC 内有足量有声帧，避免
    np.interp 'sample points is empty' 崩溃）；间隔 < merge_gap 的合并。
    """
    if not windows:
        return []
    wins = sorted(windows)
    segs = []
    for s, e in wins:
        if segs and s - segs[-1][1] < merge_gap:
            segs[-1][1] = max(segs[-1][1], e)
        else:
            segs.append([s, e])
    out = []
    for s, e in segs:
        if e - s < min_len:
            mid = (s + e) / 2
            s, e = mid - min_len / 2, mid + min_len / 2
        out.append((s, e))
    return out


def reinject(cover_path, source_path, orig_path, out_path, windows,
             rvc_root, model='mako.pth', fade=0.15, pad=0.6):
    """分段推理 + 全曲共享 F0 的亚谐波重注入。

    - 优质 F0（原唱 RMVPE∩pyworld 共识）全曲只提取一次，所有段共享。
    - 每个合并段单独喂给 vc_single（短段→显存低，与初代 RVC 分段拼接同理）。
    - 每段独立 try/except：某段失败就跳过、保留原音频，绝不让整体崩溃。
    - 每段结束 del 中间张量 + empty_cache，杜绝显存累积。
    """
    import soundfile as sf
    import librosa
    import torch
    rvc_root = os.path.abspath(rvc_root)
    source_path = os.path.abspath(source_path)
    cwd = os.getcwd()
    argv = sys.argv[:]
    sys.argv = [argv[0]]
    os.chdir(rvc_root)
    sys.path.insert(0, rvc_root)
    os.environ.setdefault('weight_root', 'assets/weights')
    os.environ.setdefault('index_root', 'logs')
    os.environ.setdefault('rmvpe_root', 'assets/rmvpe')
    sys.modules.setdefault('webui', types.ModuleType('webui'))
    try:
        from infer.rmvpe import RMVPE
        from configs.config import Config
        from infer.vc.modules import VC

        cov = _rd(cover_path)
        src = _rd(source_path)
        dur = len(cov) / SR
        n = min(len(cov), len(src))
        cov, src = cov[:n], src[:n]

        # 优质 F0：全曲共享，只提取一次
        rmvpe = RMVPE(os.path.join(rvc_root, 'assets', 'rmvpe', 'rmvpe.pt'),
                      is_half=False, device='cuda')
        tgt_f0 = _consensus_f0(_rd(orig_path, SR16), rmvpe)
        del rmvpe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        cfg = Config()
        vc = VC(cfg)
        vc.get_vc(model)
        out = cov.copy()
        orig_get_f0 = vc.pipeline.get_f0
        pad_frames = vc.pipeline.t_pad // HOP
        f0_min = 1127 * np.log(1 + 50 / 700)
        f0_max = 1127 * np.log(1 + 1100 / 700)
        count = [0]
        tmpdir = os.path.dirname(out_path)
        segs = _merge_segments(windows)
        ok_segs = []

        try:
            for wi, (s0, s1) in enumerate(segs):
                seg_a = max(0.0, s0 - pad)
                seg_b = min(dur, s1 + pad)
                inj = (s0, s1)

                segpath = os.path.join(tmpdir, '_rj_seg_%d.wav' % wi)
                sf.write(segpath, src[int(seg_a * SR):int(seg_b * SR)], SR)

                def patched_get_f0(x, p_len, f0_up_key, f0_method,
                                   _inj=inj, _seg_a=seg_a):
                    _, f0bak = orig_get_f0(x, p_len, f0_up_key, f0_method)
                    f = f0bak.copy()
                    for i in range(p_len):
                        t_abs = _seg_a + (i - pad_frames) * HOP / SR16
                        if _inj[0] <= t_abs <= _inj[1]:
                            k = int(round(t_abs * SR16 / HOP))
                            if 0 <= k < len(tgt_f0) and tgt_f0[k] > 0:
                                f[i] = tgt_f0[k] * (2 ** (f0_up_key / 12))
                                count[0] += 1
                    fm = 1127 * np.log1p(f / 700)
                    fm[fm > 0] = (fm[fm > 0] - f0_min) * 254 / (f0_max - f0_min) + 1
                    fm[fm <= 1] = 1
                    fm[fm > 255] = 255
                    return np.rint(fm).astype(np.int32), f.astype(np.float32)

                vc.pipeline.get_f0 = patched_get_f0
                try:
                    _, res = vc.vc_single(0, segpath, 0, 'rmvpe', '',
                                          0.5, 0, 0.33, 0.33)
                    sr_out, data = res
                    data = np.asarray(data)
                    if data.dtype != np.float32:
                        data = data.astype(np.float32) / 32768.0
                    if sr_out != SR:
                        data = librosa.resample(data, orig_sr=int(sr_out), target_sr=SR)

                    # 拼回：窗口范围（不加 pad）用淡入淡出
                    a, b = int(s0 * SR), int(s1 * SR)
                    ca, cb = a - int(seg_a * SR), b - int(seg_a * SR)
                    rep = data[ca:cb]
                    L = min(len(rep), b - a)
                    if L > 0:
                        f = min(int(fade * SR), L // 3)
                        w = np.ones(L, dtype=np.float32)
                        if f > 0:
                            ramp = np.sin(np.linspace(0, np.pi / 2, f)) ** 2
                            w[:f] = ramp
                            w[-f:] = ramp[::-1]
                        out[a:a + L] = rep[:L] * w + cov[a:a + L] * (1 - w)
                        ok_segs.append((s0, s1))
                except Exception as e:
                    print('[reinject] segment %.2f-%.2f failed, skipped: %s'
                          % (s0, s1, str(e)[:120]), flush=True)
                finally:
                    vc.pipeline.get_f0 = orig_get_f0
                    try:
                        os.remove(segpath)
                    except OSError:
                        pass
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        finally:
            del vc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        sf.write(out_path, out.astype(np.float32), SR)
        print('[reinject] %d/%d segments, %d injected frames -> %s'
              % (len(ok_segs), len(segs), count[0], os.path.basename(out_path)),
              flush=True)
        return out_path
    finally:
        os.chdir(cwd)
        sys.argv = argv
