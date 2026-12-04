# -*- coding: utf-8 -*-
"""音符内短时亚谐波跌落的泛化根治：原唱共识 F0 注入 + RVC 局部重转换。

只在 pitchfix 判定「音符整体在调、但内部短时跌落 300–900 cents」时调用。
没有这类段落时直接返回 None，主流程逐样本不变。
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
    # 只做声段内 5 帧中值，不跨静音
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


def find_windows(cover_path, notes, rvc_root, pitch_tol=60.0):
    """返回需要重转换的 [(start_sec, end_sec)]，没有则空列表。"""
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
        dips = core.find_subharmonic_dips(raw, hz)
        for i, j in dips:
            wins.append((round(t0 + i * 0.01, 3), round(t0 + j * 0.01, 3)))
    # 合并相近窗口
    wins.sort()
    merged = []
    for s, e in wins:
        if merged and s - merged[-1][1] < 0.4:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def reinject(cover_path, source_path, orig_path, out_path, windows,
             rvc_root, model='mako.pth', pad=2.0, fade=0.15):
    """对 windows 做 F0 注入重转换并拼回，返回输出路径；失败抛异常。"""
    import soundfile as sf
    import librosa
    rvc_root = os.path.abspath(rvc_root)
    cwd = os.getcwd()
    argv = sys.argv[:]
    sys.argv = [argv[0]]          # RVC 模块导入时会解析 argv，隔离 worker 参数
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

        dur = len(_rd(cover_path)) / SR
        rmvpe = RMVPE(os.path.join(rvc_root, 'assets', 'rmvpe', 'rmvpe.pt'),
                      is_half=False, device='cuda')
        orig16 = _rd(orig_path, SR16)
        tgt_f0 = _consensus_f0(orig16, rmvpe)

        cfg = Config()
        vc = VC(cfg)
        vc.get_vc(model)
        src = _rd(source_path)
        cov = _rd(cover_path)
        out = cov.copy()
        orig_get_f0 = vc.pipeline.get_f0
        pad_frames = vc.pipeline.t_pad // HOP
        f0_min = 1127 * np.log(1 + 50 / 700)
        f0_max = 1127 * np.log(1 + 1100 / 700)
        count = [0]

        for wi, (s0, s1) in enumerate(windows):
            seg0 = max(0.0, s0 - pad)
            seg1 = min(dur, s1 + pad)
            inj0, inj1 = max(0.0, s0 - 0.2), min(dur, s1 + 0.2)
            pl0, pl1 = max(0.0, s0 - 0.1), min(dur, s1 + 0.1)

            segwav = os.path.join(os.path.dirname(out_path),
                                  '_reinject_src_%d.wav' % wi)
            sf.write(segwav, src[int(seg0 * SR):int(seg1 * SR)], SR)

            def patched_get_f0(x, p_len, f0_up_key, f0_method,
                               _inj=(inj0, inj1), _seg0=seg0):
                _, f0bak = orig_get_f0(x, p_len, f0_up_key, f0_method)
                inj = f0bak.copy()
                for i in range(p_len):
                    t_abs = _seg0 + (i - pad_frames) * HOP / SR16
                    if _inj[0] <= t_abs <= _inj[1]:
                        k = int(round(t_abs * SR16 / HOP))
                        if 0 <= k < len(tgt_f0) and tgt_f0[k] > 0:
                            inj[i] = tgt_f0[k] * (2 ** (f0_up_key / 12))
                            count[0] += 1
                fm = 1127 * np.log1p(inj / 700)
                fm[fm > 0] = (fm[fm > 0] - f0_min) * 254 / (f0_max - f0_min) + 1
                fm[fm <= 1] = 1
                fm[fm > 255] = 255
                return np.rint(fm).astype(np.int32), inj.astype(np.float32)

            vc.pipeline.get_f0 = patched_get_f0
            try:
                _, res = vc.vc_single(0, segwav, 0, 'rmvpe', '', 0.5, 0, 0.33, 0.33)
            finally:
                vc.pipeline.get_f0 = orig_get_f0
            sr_out, data = res
            data = np.asarray(data)
            if data.dtype != np.float32:
                data = data.astype(np.float32) / 32768.0
            if sr_out != SR:
                data = librosa.resample(data, orig_sr=int(sr_out), target_sr=SR)

            a, b = int(pl0 * SR), int(pl1 * SR)
            ca, cb = a - int(seg0 * SR), b - int(seg0 * SR)
            rep = data[ca:cb]
            L = len(rep)
            if L <= 0:
                continue
            f = min(int(fade * SR), L // 3)
            w = np.ones(L, dtype=np.float32)
            if f > 0:
                ramp = np.sin(np.linspace(0, np.pi / 2, f)) ** 2
                w[:f] = ramp
                w[-f:] = ramp[::-1]
            out[a:b] = rep * w + cov[a:b] * (1 - w)
            try:
                os.remove(segwav)
            except OSError:
                pass

        sf.write(out_path, out.astype(np.float32), SR)
        print('[reinject] %d windows, %d injected frames -> %s'
              % (len(windows), count[0], os.path.basename(out_path)), flush=True)
        return out_path
    finally:
        os.chdir(cwd)
        sys.argv = argv
