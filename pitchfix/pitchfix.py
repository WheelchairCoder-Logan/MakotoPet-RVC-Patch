# -*- coding: utf-8 -*-
"""pitchfix.py — 翻唱音高自动校准（通用版，零人工确认）

输入：原唱（整曲混音 或 已分离人声）+ 翻唱人声
输出：校准后的翻唱人声 + 决策报告 JSON

设计原则（来自实测教训）：
  * 只改「有证据的错音」，其余样本逐位保留 —— 不做全曲重合成。
    PSOLA 会按目标曲线重新合成整轨，若把 RMVPE 的误读当真值，会把
    本来唱对的音"重新唱错"。因此只在需要变调的区间做局部重合成。
  * 判据用「音符」而非「逐帧 F0」：逐帧 F0 会被亚谐波/八度跳变污染，
    音符级转录（GAME）音乐上自洽，且能给出边界时长。
  * 用原唱频谱做二次仲裁：GAME 在长音/双声部处会抓错声部，
    用两侧谐波总支撑比较来判断"到底谁是对的"。
  * 保守优先：证据不足就不改。改坏一个正确音符的代价远大于漏掉一个错音。

用法：
  # A. 全自动（会给原曲先做人声分离）
  python pitchfix.py --song 原曲.wav --cover 翻唱人声.wav --out out.wav --lang ja

  # B. 已有分离好的原唱人声（更快，推荐在 RVC 流水线内使用）
  python pitchfix.py --orig-vocal 原唱人声.wav --cover 翻唱人声.wav --out out.wav

  # C. 只看报告不改音频
  python pitchfix.py --orig-vocal a.wav --cover b.wav --out /tmp/x.wav --dry-run
"""
import os
import sys
import json
import time
import argparse
import shutil
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 44100
HOP = 441
SR16, HOP16 = 16000, 160

DEFAULT_GAME_MODELS = [
    os.path.join(HERE, '..', 'assets', 'pitchfix_game', 'medium'),
    os.path.join(HERE, '..', 'assets', 'pitchfix_game', 'small'),
    os.path.join(HERE, '..', '_game', 'medium'),
    os.path.join(HERE, '..', '_game', 'small'),
    os.path.join(HERE, 'models', 'game-medium'),
    os.path.join(HERE, 'models', 'game-small'),
]

RVC_CANDIDATES = [
    os.environ.get('RVC_ROOT', ''),
    os.getcwd(),
    os.path.dirname(HERE),                 # pitchfix/ 的上一级即 RVC 根
    os.path.join(HERE, '..', '..'),        # 兼容 pitchfix 放在子目录里的布局
]


# ---------------------------------------------------------------- 基础工具

def abspath(p):
    return os.path.abspath(os.path.expanduser(p)) if p else p


def rd(p, sr, mono=True):
    import soundfile as sf
    import librosa
    x, s = sf.read(p, dtype='float32', always_2d=True)
    x = x.mean(1) if mono else x
    if s != sr:
        x = librosa.resample(x, orig_sr=s, target_sr=sr)
    return x


def cents(a, b):
    import numpy as np
    return 1200 * np.log2(np.maximum(a, 1e-9) / np.maximum(b, 1e-9))


def rolling_median(x, win):
    import numpy as np
    out = x.copy()
    half = max(1, win // 2)
    idx = np.where(x > 0)[0]
    for i in idx:
        lo = np.searchsorted(idx, i - half)
        hi = np.searchsorted(idx, i + half, side='right')
        out[i] = np.median(x[idx[lo:hi]])
    return out


def find_rvc_root(explicit=None):
    for c in ([explicit] if explicit else []) + RVC_CANDIDATES:
        if c and os.path.isfile(os.path.join(c, 'infer', 'rmvpe.py')):
            return os.path.abspath(c)
    raise SystemExit('RVC root not found (need infer/rmvpe.py); use --rvc-root')


def find_game_model(explicit=None):
    if explicit:
        return abspath(explicit)
    import glob
    for base in DEFAULT_GAME_MODELS:
        hits = sorted(glob.glob(os.path.join(base, 'GAME-*')))
        for h in hits:
            if os.path.isfile(os.path.join(h, 'encoder.onnx')):
                return os.path.abspath(h)
    raise SystemExit('GAME ONNX dir not found (need encoder.onnx); use --game-model')


# ---------------------------------------------------------------- 原唱分离

def separate_vocal(song, rvc_root, out_dir):
    """用 BS-RoFormer 分离原曲人声，返回 (vocal_path, inst_path)。"""
    import glob
    import types
    os.environ.setdefault('RVC_CUDA_GRAPH', '0')
    sys.path.insert(0, rvc_root)
    sys.modules.setdefault('webui', types.ModuleType('webui'))
    cwd = os.getcwd()
    try:
        os.chdir(rvc_root)          # uvr5 内部用 ./i18n/locale 等相对路径
        from tools.uvr5.bsroformer import Roformer_Loader

        pats = ['assets/pymss_weights/*roformer*368*.ckpt', 'assets/pymss_weights/*roformer*.ckpt',
                'assets/uvr5_weights/*roformer*.ckpt']
        model = None
        for p in pats:
            hits = sorted(glob.glob(os.path.join(rvc_root, p)))
            if hits:
                model = hits[0]
                break
        if not model:
            raise SystemExit('BS-RoFormer weights not found (assets/pymss_weights/*roformer*.ckpt)')

        vroot = os.path.join(out_dir, 'vocal')
        iroot = os.path.join(out_dir, 'inst')
        os.makedirs(vroot, exist_ok=True)
        os.makedirs(iroot, exist_ok=True)
        print('[sep] %s' % os.path.basename(model), flush=True)
        sep = Roformer_Loader(model, '', 'cuda', True)
        sep.run_folder(song, vroot, iroot, 'wav')
    finally:
        os.chdir(cwd)

    voc = sorted(glob.glob(os.path.join(vroot, '*.wav')))
    ins = sorted(glob.glob(os.path.join(iroot, '*.wav')))
    if not voc:
        raise SystemExit('separation produced nothing in %s' % vroot)
    return voc[0], (ins[0] if ins else None)


# ---------------------------------------------------------------- GAME 音符

def cpu_load(sample_sec=0.25):
    """当前整机 CPU 占用（0..1），无第三方依赖；非 Windows 返回 None。"""
    if os.name != 'nt':
        return None
    try:
        import ctypes
        import time as _t
        k = ctypes.windll.kernel32

        class _FT(ctypes.Structure):
            _fields_ = [('lo', ctypes.c_uint32), ('hi', ctypes.c_uint32)]

        def _ft():
            idle, kern, user = _FT(), _FT(), _FT()
            k.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
            return ((idle.hi << 32) | idle.lo), ((kern.hi << 32) | kern.lo)

        i0, t0 = _ft()
        _t.sleep(sample_sec)
        i1, t1 = _ft()
        if t1 <= t0:
            return None
        return max(0.0, min(1.0, 1.0 - (i1 - i0) / float(t1 - t0)))
    except Exception:
        return None


def pick_threads():
    """按核数与当前负载选 GAME 的 CPU 线程数，兼顾速度与不卡前台。"""
    env = os.environ.get('PITCHFIX_THREADS')
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    cores = os.cpu_count() or 4
    base = max(2, min(8, cores // 3))
    load = cpu_load()
    if load is not None and load > 0.55:
        base = max(2, base // 2)
    return base


class GameExtractor:
    """openvpi/GAME 官方 ONNX 推理封装（音符级 MIDI）。

    CPU 推理默认会吃满所有核心。这里按「核数 // 3，上限 8，负载高时减半」
    选线程，再由调用方把进程降到 Below Normal，避免抢占前台应用。
    """

    def __init__(self, model_dir, threads=None):
        import onnxruntime as ort
        self.dir = model_dir
        cfg_p = os.path.join(model_dir, 'config.json')
        self.cfg = json.load(open(cfg_p, encoding='utf8'))
        if threads is None:
            threads = pick_threads()
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        prov = 'CUDAExecutionProvider' if 'CUDAExecutionProvider' in ort.get_available_providers() \
            else 'CPUExecutionProvider'

        def s(n):
            return ort.InferenceSession(os.path.join(model_dir, n), so, providers=[prov])

        self.enc = s('encoder.onnx')
        self.seg = s('segmenter.onnx')
        self.d2b = s('dur2bd.onnx')
        self.b2d = s('bd2dur.onnx')
        self.est = s('estimator.onnx')
        self.sr = self.cfg['samplerate']
        self.ts = self.cfg['timestep']
        self.loop = self.cfg.get('loop', True)
        self.provider = prov
        self.threads = threads
        _ld = cpu_load(0.15)
        print('[game] model=%s provider=%s threads=%d cores=%s load=%s'
              % (os.path.basename(model_dir), prov, threads, os.cpu_count(),
                 'n/a' if _ld is None else '%.0f%%' % (_ld * 100)),
              flush=True)

    def extract(self, wav, lang='ja', nsteps=8, t0=0.0, seg_thr=0.2, radius=2,
                presence_thr=0.2, chunk_sec=120.0, trim_silence=False):
        """按块转录。trim_silence 会裁掉块首尾 >1.5s 的静音（各留 0.3s 余量），
        整曲约省 13% 推理时间，但会改变该块的时长输入，而 GAME 对块长敏感，
        音符边界可能轻微变化——默认关闭，追求速度时再打开。"""
        import numpy as np
        wav = np.asarray(wav, dtype=np.float32)
        chunk = int(chunk_sec * self.sr)
        out = []
        peak = float(np.abs(wav).max()) or 1.0
        thr = peak * (10 ** (-45 / 20.0))
        for st in range(0, len(wav), chunk):
            seg = wav[st:st + chunk]
            if len(seg) < self.sr * 0.3:
                continue
            a, b = 0, len(seg)
            if trim_silence:
                hop = int(self.sr * 0.05)
                nfr = len(seg) // hop
                if nfr:
                    env = np.abs(seg[:nfr * hop].reshape(nfr, hop)).max(1)
                    live = np.where(env > thr)[0]
                    if not len(live):          # 整块静音，跳过推理
                        continue
                    pad = 6                    # 0.3s 余量
                    min_gap = 30               # 只有 >1.5s 的真实间隙才裁，避免误剪气声
                    lead = live[0]
                    tail = nfr - 1 - live[-1]
                    a = max(0, lead - pad) * hop if lead >= min_gap else 0
                    b = (min(len(seg), (live[-1] + 1 + pad) * hop)
                         if tail >= min_gap else len(seg))
            sub = seg[a:b]
            if len(sub) < self.sr * 0.3:
                continue
            bounds_, d_, p, sc = self._run(sub, lang, nsteps, t0, seg_thr, radius,
                                           presence_thr)
            n = int(round(len(sub) / self.sr / self.ts))
            bounds_ = bounds_[:n]
            starts = list(np.where(bounds_)[0])
            if not starts or starts[0] != 0:
                starts = [0] + starts
            ends = starts[1:] + [n]
            base = (st + a) / float(self.sr)
            for k, (s0, e0) in enumerate(zip(starts, ends)):
                if k >= len(sc) or not p[k]:
                    continue
                out.append({'t0': base + s0 * self.ts, 't1': base + e0 * self.ts,
                            'midi': float(sc[k]),
                            'hz': float(440 * 2 ** ((sc[k] - 69) / 12))})
        return out

    def _run(self, wav, lang, nsteps, t0, seg_thr, radius, presence_thr):
        import numpy as np
        wf = wav[None, :]
        dur = np.array([len(wav) / self.sr], dtype=np.float32)
        x_seg, x_est, maskT = self.enc.run(None, {'waveform': wf, 'duration': dur})
        known = self.d2b.run(None, {'durations': dur[None, :], 'maskT': maskT})[0]
        lid = np.array([self.cfg.get('languages', {}).get(lang, 0)], dtype=np.int64)
        bounds = known.copy()
        if self.loop:
            ts = [t0 + i * (1 - t0) / nsteps for i in range(nsteps)]
            for ti in ts:
                bounds = self.seg.run(None, {
                    'x_seg': x_seg, 'language': lid, 'known_boundaries': known,
                    'prev_boundaries': bounds, 't': np.array([ti], dtype=np.float32),
                    'maskT': maskT, 'threshold': np.array(seg_thr, dtype=np.float32),
                    'radius': np.array(radius, dtype=np.int64)})[0]
        else:
            bounds = self.seg.run(None, {
                'x_seg': x_seg, 'language': lid, 'known_boundaries': known,
                'prev_boundaries': bounds, 't': np.array([0.0], dtype=np.float32),
                'maskT': maskT, 'threshold': np.array(seg_thr, dtype=np.float32),
                'radius': np.array(radius, dtype=np.int64)})[0]
        durations, maskN = self.b2d.run(None, {'boundaries': bounds, 'maskT': maskT})
        presence, scores = self.est.run(None, {
            'x_est': x_est, 'boundaries': bounds, 'maskT': maskT,
            'maskN': maskN, 'threshold': np.array(presence_thr, dtype=np.float32)})
        return bounds[0], durations[0], presence[0], scores[0]


# ---------------------------------------------------------------- 翻唱 F0

def estimate_cover_f0(cover16, rvc_root, device='cuda', chunk_sec=0):
    import numpy as np
    import types
    os.environ.setdefault('RVC_CUDA_GRAPH', '0')
    cwd = os.getcwd()
    try:
        os.chdir(rvc_root)
        sys.path.insert(0, rvc_root)
        sys.modules.setdefault('webui', types.ModuleType('webui'))
        os.environ.setdefault('rmvpe_root', os.path.join(rvc_root, 'assets', 'rmvpe'))
        try:
            from _gpu_guard import safe_infer, release   # 可选：显存守护
        except Exception:
            def safe_infer(m, x, **kw):
                return m.infer_from_audio(x, thred=kw.get('thred', 0.03))

            def release(m):
                return None
        from infer.rmvpe import RMVPE
        m = RMVPE(os.path.join(rvc_root, 'assets', 'rmvpe', 'rmvpe.pt'),
                  is_half=False, device=device)
        if not chunk_sec:
            out = np.asarray(safe_infer(m, cover16, thred=0.03, verbose=False), dtype=float)
        else:
            blk = int(16000 * chunk_sec)
            parts = [np.asarray(safe_infer(m, cover16[st:st + blk], thred=0.03, verbose=False),
                                dtype=float)
                     for st in range(0, len(cover16), blk)]
            out = np.concatenate(parts) if parts else np.zeros(0)
        release(m)
        return out
    finally:
        os.chdir(cwd)


# ---------------------------------------------------------------- 核心

def spectrum(x, t0, t1, lo=120.0, hi=4200.0, nfft_min=1024):
    """取 [t0,t1] 的归一化幅度谱，返回 (freq, mag)；太短返回 (None, None)。"""
    import numpy as np
    a, b = int(t0 * SR), int(t1 * SR)
    seg = x[a:b]
    if len(seg) < nfft_min:
        return None, None
    seg = seg * np.hanning(len(seg))
    n = 1 << int(np.ceil(np.log2(len(seg))))
    sp = np.abs(np.fft.rfft(seg, n))
    fr = np.fft.rfftfreq(n, 1 / SR)
    bd = (fr > lo) & (fr < hi)
    f, s = fr[bd], sp[bd]
    return (f, s / s.max()) if len(s) else (None, None)


def peak_at(f, s, hz, tol=0.022):
    """谱中 hz 附近（±tol 相对）的最大归一化幅度。"""
    import numpy as np
    if f is None or hz <= 0:
        return 0.0
    m = np.abs(f - hz) < hz * tol
    return float(s[m].max()) if m.any() else 0.0


def parse_protect(text):
    """解析 "a-b,c-d" 为 [(a,b),...]，非法项给出提示而不是静默丢弃。"""
    out = []
    for raw in (text or '').split(','):
        txt = raw.strip()
        if not txt:
            continue
        try:
            a, b = txt.split('-')
            a, b = float(a), float(b)
            if b <= a:
                raise ValueError('end <= start')
            out.append((a, b))
        except ValueError as e:
            print('[warn] ignore bad --protect "%s" (%s)' % (txt, e), flush=True)
    return out


def find_subharmonic_dips(v, hz, min_frames=3, max_frames=25, edge=3):
    """在「音符整体在调」的前提下找短时亚谐波跌落段。

    v 为音符内的 10ms F0 帧，hz 为该音符的目标频率。返回 [(i, j)] 相对索引。
    条件：连续 300–900 cents 的向下跌落，前后各 edge 帧仍在调，
    避免出现整个音符跑调或音符边界滑音被误判。
    """
    import numpy as np
    n = len(v)
    if n < 2 * edge + min_frames:
        return []
    ok = v > 0
    dev = np.zeros(n)
    dev[ok] = cents(v[ok], hz)
    bad = ok & (dev < -300) & (dev > -900)

    def in_tune(part):
        good = part[part > 0]
        return good.size > 0 and np.median(np.abs(cents(good, hz))) < 150

    dips = []
    i = 0
    while i < n:
        if not bad[i]:
            i += 1
            continue
        j = i
        while j < n and bad[j]:
            j += 1
        length = j - i
        if (edge <= i and j + edge <= n and min_frames <= length <= max_frames
                and in_tune(v[i - edge:i]) and in_tune(v[j:j + edge])):
            dips.append((i, j))
        i = j
    return dips


def analyse_and_calibrate(orig_hi, cover_hi, f0, notes, args):
    """返回 (决策列表, 目标 F0 曲线, 统计)。不写文件，便于 dry-run。"""
    import numpy as np

    spec = lambda t0, t1: spectrum(orig_hi, t0, t1)     # noqa: E731
    pk = peak_at

    if abs(len(f0) * 0.01 - len(cover_hi) / SR) > 0.5:
        print('[warn] f0 frames (%d) not aligned to 10ms grid of %.1fs audio'
              % (len(f0), len(cover_hi) / SR), flush=True)

    protects = parse_protect(args.protect)

    def protected(t0, t1):
        return any(not (t1 < a or t0 > b) for a, b in protects)

    nfr = len(f0)
    ratio = np.ones(nfr)
    fixed_mask = np.zeros(nfr, dtype=bool)
    decisions = []

    # 原唱 RMVPE 基频：用于「翻唱已经贴合原唱、GAME 却要大改」的门控。
    # 这类音符修完反而偏离原唱（16s/63.8s/99s 实测），属于误修。
    orig_f0 = None
    if not getattr(args, 'no_orig_guard', False):
        try:
            import librosa
            x16 = librosa.resample(orig_hi, orig_sr=SR, target_sr=16000)
            orig_f0 = np.asarray(estimate_cover_f0(
                x16, find_rvc_root(args.rvc_root), device=args.device, chunk_sec=0))
        except Exception as e:
            print('[warn] orig F0 guard unavailable: %s' % str(e)[:120], flush=True)
            orig_f0 = None

    # ---- 原唱参照质量预扫描（歌级）----
    # 门控的前提是「原唱 F0 可信」。若整首歌里出现大量「翻唱≈原唱、
    # GAME 要求大改、而原唱在其 F0 处几乎没有谐波支撑」的音符，说明该歌
    # 的原唱分离轨整体把高音读成了亚谐波（CryForMe 实测 8 段：真实
    # 463Hz 读成 350Hz），此时门控前提失效，整首歌的这类音符都应放行。
    # 单段偶发（BadApple 1 段 / 鸟之诗 4 段）不触发，保持原行为不变。
    _GUARD_TRUST_F0 = True
    try:
        if orig_f0 is not None and len(f0) > 0:
            _pk_g = peak_at
            _n_tot = 0; _n_bad = 0
            for _o in notes:
                _a = int(round(_o['t0'] * 100))
                _b = min(int(round(_o['t1'] * 100)), len(f0))
                if _b - _a < 3:
                    continue
                _cv = f0[_a:_b]; _cv = _cv[_cv > 0]
                if len(_cv) < 3:
                    continue
                _ob = min(_b, len(orig_f0))
                _ov = orig_f0[_a:_ob]; _ov = _ov[_ov > 0]
                if len(_ov) < 3:
                    continue
                _cvm = float(np.median(_cv)); _om = float(np.median(_ov))
                if abs(float(cents(_cvm, _om))) >= 50:
                    continue
                if abs(float(cents(_o['hz'], _om))) <= 50:
                    continue
                _n_tot += 1
                _fg, _sg = spectrum(orig_hi, _o['t0'], _o['t1'])
                _sup = 0.0
                if _fg is not None:
                    _sup = _pk_g(_fg, _sg, _om) + _pk_g(_fg, _sg, _om * 2) * 0.8
                if _sup < 0.40:
                    _n_bad += 1
            if _n_bad >= 5:
                _GUARD_TRUST_F0 = False
                print('[gate] 原唱参照整体不可信：%d/%d 段 orig F0 无谐波支撑，'
                      '关闭一致性门控' % (_n_bad, _n_tot), flush=True)
            else:
                print('[gate] 原唱参照可信（%d/%d 段可疑），保持一致性门控'
                      % (_n_bad, _n_tot), flush=True)
    except Exception as _e:
        print('[gate] 预扫描跳过: %s' % str(_e)[:100], flush=True)

    for o in notes:
        if o['t1'] - o['t0'] < args.min_note:
            continue
        if protected(o['t0'], o['t1']):
            decisions.append(_rej(o, 'protected'))
            continue
        a, b = int(round(o['t0'] * 100)), min(int(round(o['t1'] * 100)), nfr)
        if b - a < 3:
            decisions.append(_rej(o, 'too-short'))
            continue
        raw = f0[a:b]
        v = raw[raw > 0]
        if len(v) < 3:
            decisions.append(_rej(o, 'unvoiced'))
            continue
        cv = float(np.median(v))
        c = float(cents(cv, o['hz']))
        cf = c - 1200 * np.round(c / 1200)

        # ---- 长音符 4:3 亚谐波误读 ----
        # 翻唱与 GAME 同时落在亚谐波上时 cf ~= 0，下面的 in-tune 会跳过，
        # 但实际音高低了约 500 cents。仅对长音符用谐波列证据纠正。
        if orig_hi is not None and (o['t1'] - o['t0']) >= 0.8:
            _r43, _s43, _nw = subharmonic_43_score(
                orig_hi, SR, o['t0'], o['t1'], cv)
            if _nw >= 2 and _r43 >= 1.2 and _s43 >= 0.5:
                _tgt = refine_subharmonic(orig_hi, o['t0'], o['t1'], cv)
                _csh = float(cents(_tgt, cv))
                if abs(_csh) <= args.max_shift:
                    seg = f0[a:b]
                    local = np.where(seg > 0,
                                     np.clip(seg / cv, 0.9438, 1.0595), 1.0)
                    with np.errstate(divide='ignore', invalid='ignore'):
                        ratio[a:b] = np.where(
                            seg > 0, _tgt * local / np.maximum(seg, 1e-9),
                            _tgt / cv)
                    fixed_mask[a:b] = True
                    decisions.append({
                        'act': 'fix', 't0': round(o['t0'], 3),
                        't1': round(o['t1'], 3), 'from': round(cv, 1),
                        'to': round(_tgt, 1), 'cents': round(_csh, 0),
                        'why': 'subharmonic-4-3', 'r43': round(_r43, 2),
                        'supp43': round(_s43, 2), 'windows': _nw,
                        'conf': round(_r43, 2)})
                    print('[fix] %.2f-%.2f 4:3 亚谐波误读 %.0f->%.0f Hz '
                          '(%+.0fc, r43=%.2f, %d窗)'
                          % (o['t0'], o['t1'], cv, _tgt, _csh, _r43, _nw),
                          flush=True)
                    continue
        if abs(cf) < args.pitch_tol:
            # 音符整体在调，但中间可能有短时亚谐波跌落（31s 型电音）。
            # 仅修这些帧，前后仍在调，GAME 支撑度须足够。
            dips = find_subharmonic_dips(raw, o['hz'])
            if dips:
                f, s = spec(o['t0'], o['t1'])
                g1 = pk(f, s, o['hz']); g2 = pk(f, s, o['hz'] * 2)
                g3 = pk(f, s, o['hz'] * 3)
                supp_g = g1 + g2 * 0.8 + g3 * 0.5
                if supp_g >= args.min_support:
                    # PSOLA 对 >300 cents 的大跨度会失手，这里只记录，
                    # 实际修复由 pitchfix/reinject.py 的 F0 注入重转换完成。
                    decisions.append({
                        'act': 'subharmonic',
                        'action': 'reinject',
                        't0': round(o['t0'] + dips[0][0] * 0.01, 3),
                        't1': round(o['t0'] + dips[-1][1] * 0.01, 3),
                        'from': round(float(np.median(raw[dips[0][0]:dips[0][1]][
                            raw[dips[0][0]:dips[0][1]] > 0])), 1),
                        'to': round(o['hz'], 1),
                        'dips': [[round(o['t0'] + i * 0.01, 3),
                                  round(o['t0'] + j * 0.01, 3)] for i, j in dips],
                        'supp_g': round(supp_g, 2),
                    })
                    continue
            decisions.append(_rej(o, 'in-tune', cv=cv, cf=cf))
            continue
        if abs(cf) > args.max_shift:
            decisions.append(_rej(o, 'shift-too-big', cv=cv, cf=cf))
            continue

        # 原唱一致性门控：翻唱已经贴合原唱、GAME 却要求大改时不要修。
        # 实测 16s / 63.8s / 99s 这类音符修完反而偏离原唱 57–111 cents。
        if orig_f0 is not None and len(orig_f0) >= b:
            ov = orig_f0[a:b]
            ov = ov[ov > 0]
            if len(ov) >= 3:
                om = float(np.median(ov))
                co = abs(float(cents(cv, om)))
                # GAME 目标相对「原唱」的偏差，而不是相对翻唱的 cf。
                # 16s 处 cf 只有 -64，但 GAME 比原唱高 66cents，旧判据漏掉了。
                cg = abs(float(cents(o['hz'], om)))
                # 仅当 GAME 目标与原唱呈「精确 4:3 亚谐波关系」时才认为原唱
                # 自身读错（CryForMe 224.95s：orig 352Hz ↔ GAME 475Hz，
                # 差 23c）。偏差 85c 的 225.63s 属于 GAME 自身采样误差，
                # 原唱与翻唱（315Hz）本来就对，仍需门控拦截。
                _ratio43 = abs(cg - 498.0) <= 40.0
                if co < 50 and cg > 50 and (_GUARD_TRUST_F0 or not _ratio43):
                    d = _rej(o, 'already-matches-orig', cv=cv, cf=cf)
                    d['orig_hz'] = round(om, 1)
                    d['orig_dev'] = round(co, 1)
                    decisions.append(d)
                    continue

        f, s = spec(o['t0'], o['t1'])
        g1 = pk(f, s, o['hz']); g2 = pk(f, s, o['hz'] * 2); g3 = pk(f, s, o['hz'] * 3)
        c1 = pk(f, s, cv); c2 = pk(f, s, cv * 2)
        supp_g = g1 + g2 * 0.8 + g3 * 0.5
        supp_c = c1 + c2 * 0.8
        if supp_g < args.min_support:
            decisions.append(_rej(o, 'game-unsupported', cv=cv, cf=cf,
                                  supp_g=supp_g, supp_c=supp_c))
            continue
        if supp_c > supp_g * args.support_ratio:
            decisions.append(_rej(o, 'both-valid', cv=cv, cf=cf,
                                  supp_g=supp_g, supp_c=supp_c))
            continue
        if c1 > args.cover_peak:
            decisions.append(_rej(o, 'cover-peak-strong', cv=cv, cf=cf,
                                  supp_g=supp_g, supp_c=supp_c))
            continue

        seg = f0[a:b]
        local = np.where(seg > 0, np.clip(seg / cv, 0.9438, 1.0595), 1.0)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio[a:b] = np.where(seg > 0, o['hz'] * local / np.maximum(seg, 1e-9),
                                  o['hz'] / cv)
        fixed_mask[a:b] = True
        decisions.append({'act': 'fix', 't0': round(o['t0'], 3), 't1': round(o['t1'], 3),
                          'from': round(cv, 1), 'to': round(o['hz'], 1),
                          'cents': round(cf, 0), 'g1': round(g1, 2), 'g2': round(g2, 2),
                          'g3': round(g3, 2), 'c1': round(c1, 2), 'c2': round(c2, 2),
                          'supp_g': round(supp_g, 2), 'supp_c': round(supp_c, 2),
                          'conf': round(supp_g - supp_c, 2)})

    # 边界平滑：让音符边界 3 帧内渐变，避免硬跳
    sm = ratio.copy()
    for i in range(1, nfr - 1):
        if abs(ratio[i] - ratio[i - 1]) > 1e-6:
            for k in range(1, 4):
                j = i - k
                if j >= 0 and abs(ratio[j] - ratio[i]) > 1e-6:
                    sm[j] = ratio[j] * (k / 4) + ratio[i] * (1 - k / 4)

    # 抖动平滑：仅限已判定要修正的音符内部
    base = rolling_median(f0, args.dezip_win)
    ok = (f0 > 0) & (base > 0) & fixed_mask
    dev = np.zeros(nfr)
    dev[ok] = np.abs(cents(f0[ok], base[ok]))
    f0s = f0.copy()
    i, nseg = 0, 0
    while i < nfr:
        if not (ok[i] and dev[i] > args.dezip_tol):
            i += 1
            continue
        j = i
        while j < nfr and ok[j] and dev[j] > args.dezip_tol:
            j += 1
        if 1 <= j - i <= 12 and not protected(i / 100.0, j / 100.0):
            f0s[i:j] = base[i:j]
            nseg += 1
        i = j

    tgt_f0 = f0s * sm
    tgt_f0[f0s <= 0] = 0
    return decisions, tgt_f0, {'dezip_segments': nseg, 'protects': protects}


def subharmonic_43_score(x, sr, t0, t1, base, win=0.6, hop=0.2):
    """长音符的 4:3 亚谐波误读检测。

    基频提取器（原曲混音 / 原唱分离轨 / GAME / RVC 翻唱）可能集体把真实
    基频读成其 4/3 倍关系的亚谐波。CryForMe 226.1-228.2s 实测：真实
    466-470Hz，四路 F0 全部读成 350Hz（=466x3/4），频谱谐波列却完整落在
    468/937/1405/1876。此时翻唱与 GAME 一致，in-tune 会直接跳过。

    判据：在该音符上取多个 0.6s 窗，比较「基频 4/3 处谐波列」与「基频处
    谐波列」的支撑强度。比值稳定大于 1.2 说明当前基频是亚谐波。长音符
    (>=0.8s) 才有 >=2 个窗，短音符与弱基频音符天然被排除，不会误伤。
    """
    import numpy as np
    ratios = []
    s43s = []
    t = t0
    while t + win <= t1 + 1e-6:
        f, s = spectrum(x, t, t + win)
        if f is not None:
            s1 = (peak_at(f, s, base) + 0.8 * peak_at(f, s, base * 2)
                  + 0.5 * peak_at(f, s, base * 3))
            s43 = (peak_at(f, s, base * 4.0 / 3.0)
                   + 0.8 * peak_at(f, s, base * 8.0 / 3.0)
                   + 0.5 * peak_at(f, s, base * 4))
            ratios.append(s43 / (s1 + 1e-9))
            s43s.append(s43)
        t += hop
    if len(ratios) < 2:
        return 0.0, 0.0, len(ratios)
    return float(np.median(ratios)), float(np.median(s43s)), len(ratios)


def refine_subharmonic(x, t0, t1, base, span=0.03, step=0.5):
    """在 base*4/3 附近搜索谐波支撑最强的基频，避开整段均值偏差。"""
    import numpy as np
    f, s = spectrum(x, t0, t1)
    target = base * 4.0 / 3.0
    if f is None:
        return target
    lo, hi = target * (1 - span), target * (1 + span)
    best_hz, best = target, -1.0
    hz = lo
    while hz <= hi:
        sc = (peak_at(f, s, hz) + 0.8 * peak_at(f, s, hz * 2)
              + 0.5 * peak_at(f, s, hz * 3))
        if sc > best:
            best, best_hz = sc, hz
        hz += step
    return best_hz


def _rej(o, why, cv=None, cf=None, supp_g=None, supp_c=None):
    d = {'act': 'skip', 'why': why, 't0': round(o['t0'], 3), 't1': round(o['t1'], 3),
         'note_hz': round(o['hz'], 1)}
    if cv is not None:
        d['cover_hz'] = round(cv, 1)
    if cf is not None:
        d['cents'] = round(cf, 0)
    if supp_g is not None:
        d['supp_g'] = round(supp_g, 2)
        d['supp_c'] = round(supp_c, 2)
    return d


def apply_psola(cover_hi, tgt_f0, f0, protects, args):
    """只对需要变调的区间做局部 PSOLA，其余样本逐位保留。"""
    import numpy as np
    import psola

    n_out = int(len(cover_hi) / HOP) + 1
    nfr = len(f0)
    tgt = np.interp(np.linspace(0, 1, n_out), np.linspace(0, 1, nfr), tgt_f0)
    src = np.interp(np.linspace(0, 1, n_out), np.linspace(0, 1, nfr), f0)
    diff = np.abs(cents(tgt, src))
    final = src.copy()
    final[diff > 25] = tgt[diff > 25]
    final[src <= 0] = 0
    for a, b in protects:
        lo, hi = max(0, int(a * SR / HOP)), min(n_out, int(b * SR / HOP))
        final[lo:hi] = src[lo:hi]

    need = np.abs(cents(final, src)) > 25
    for a, b in protects:
        need[max(0, int(a * SR / HOP)):min(n_out, int(b * SR / HOP))] = False

    out = cover_hi.copy()
    FPS = SR / HOP
    pad = int(0.20 * FPS)
    gap = int(0.25 * FPS)
    idx = np.where(need)[0]
    nblk = 0
    if len(idx):
        blocks = []
        s0 = prev = idx[0]
        for k in idx[1:]:
            if k - prev > gap:
                blocks.append((s0, prev + 1))
                s0 = k
            prev = k
        blocks.append((s0, prev + 1))
        for i0, i1 in blocks:
            a, b = max(0, i0 - pad), min(n_out, i1 + pad)
            fa, fb = int(a * HOP), min(len(cover_hi), int(b * HOP))
            ca, cb = int(i0 * HOP), min(len(cover_hi), int(i1 * HOP))
            if fb - fa < SR // 20 or cb - ca < SR // 100:
                continue
            xs = np.ascontiguousarray(cover_hi[fa:fb])
            ys = np.asarray(psola.vocode(xs, SR, target_pitch=np.nan_to_num(final[a:b]),
                                         fmin=args.fmin, fmax=args.fmax), dtype=np.float32)
            if len(ys) < fb - fa:
                ys = np.pad(ys, (0, fb - fa - len(ys)))
            ys = ys[:fb - fa]
            seg = out[ca:cb].copy()
            off = ca - fa
            seg[:] = ys[off:off + (cb - ca)]
            xf = min(int(0.012 * SR), max(1, (cb - ca) // 4))
            if xf > 0:
                w = np.linspace(0, 1, xf, dtype=np.float32)
                orig_in = cover_hi[ca:cb]
                seg[:xf] = orig_in[:xf] * (1 - w) + seg[:xf] * w
                seg[-xf:] = seg[-xf:] * (1 - w[::-1]) + orig_in[-xf:] * w[::-1]
            out[ca:cb] = seg
            nblk += 1
    return out[:len(cover_hi)], diff, nblk


# ---------------------------------------------------------------- CLI

def build_argparser():
    p = argparse.ArgumentParser(
        description='翻唱音高自动校准（GAME 音符 + 频谱仲裁 + 局部 PSOLA）')
    p.add_argument('--cover', required=True, help='翻唱人声 wav（建议为分离后的干声）')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--song', help='原曲（整曲混音），程序会自动做人声分离')
    g.add_argument('--orig-vocal', help='已分离好的原唱人声 wav')
    p.add_argument('--out', required=True, help='输出人声 wav')
    p.add_argument('--report', default=None, help='决策报告 json 路径')
    p.add_argument('--lang', default='ja', help='GAME 语言: ja/zh/en/yue')
    p.add_argument('--game-model', default=None, help='GAME ONNX 目录（默认自动查找）')
    p.add_argument('--notes-cache', default=None,
                   help='复用已提取的音符 json（GAME 采样有随机性，固定它可复现结果）')
    p.add_argument('--save-notes', action='store_true', help='把音符写进报告，便于下次复用')
    p.add_argument('--rvc-root', default=None, help='RVC 根目录（含 infer/rmvpe.py）')
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    p.add_argument('--protect', default='', help='保护区间，如 "199.03-199.66,132.8-133.4"')
    p.add_argument('--pitch-tol', type=float, default=60.0, help='判定为走音的音分阈值')
    p.add_argument('--max-shift', type=float, default=700.0, help='单音符最大修正音分')
    p.add_argument('--min-note', type=float, default=0.12, help='参与判定的最短音符(秒)')
    p.add_argument('--min-support', type=float, default=0.55, help='GAME 侧谐波最低支撑')
    p.add_argument('--support-ratio', type=float, default=0.85,
                   help='翻唱侧支撑 / GAME 侧支撑 超过该值则判为"两者都成立"'
                        '（双声部或本就唱对）')
    p.add_argument('--cover-peak', type=float, default=0.45, help='翻唱基频峰超过该值则不修')
    p.add_argument('--dezip-win', type=int, default=15)
    p.add_argument('--dezip-tol', type=float, default=150.0)
    p.add_argument('--no-orig-guard', action='store_true',
                   help='关闭原唱一致性门控（默认开启：翻唱已贴合原唱时不再按 GAME 大改）')
    p.add_argument('--f0-chunk', type=float, default=0.0,
                   help='RMVPE 分块秒数，0=整段推理（默认，与实测一致）')
    p.add_argument('--fmin', type=float, default=80.0)
    p.add_argument('--fmax', type=float, default=1200.0)
    p.add_argument('--trim-silence', action='store_true',
                   help='裁掉块首尾长静音以提速（约 13%%），会轻微改变音符边界')
    p.add_argument('--dry-run', action='store_true', help='只分析不写音频')
    return p


def main():
    _run(build_argparser().parse_args())


def calibrate(cover, out, orig_vocal=None, song=None, report=None, notes_cache=None,
              lang='ja', protect='', dry_run=False, extra=None):
    """函数式入口，供 bridge / 桌宠流水线直接调用。

    >>> from pitchfix import calibrate
    >>> calibrate('cover.wav', 'fixed.wav', song='original.wav', lang='ja')

    extra 为附加命令行参数列表，例如 ['--pitch-tol', '80']。
    """
    argv = ['--cover', cover, '--out', out, '--lang', lang]
    if song:
        argv += ['--song', song]
    if orig_vocal:
        argv += ['--orig-vocal', orig_vocal]
    if report:
        argv += ['--report', report]
    if notes_cache:
        argv += ['--notes-cache', notes_cache]
    if protect:
        argv += ['--protect', protect]
    if dry_run:
        argv += ['--dry-run']
    argv += list(extra or [])
    return _run(build_argparser().parse_args(argv))


def _run(args):
    import numpy as np
    import soundfile as sf

    args.cover = abspath(args.cover)
    args.out = abspath(args.out)
    args.song = abspath(args.song)
    args.orig_vocal = abspath(args.orig_vocal)
    args.report = abspath(args.report) if args.report else None
    args.notes_cache = abspath(args.notes_cache) if args.notes_cache else None

    rvc_root = find_rvc_root(args.rvc_root)

    # 0) 原唱人声
    tmpdir = None
    if args.song:
        tmpdir = tempfile.mkdtemp(prefix='pitchfix_')
        orig_path, _ = separate_vocal(args.song, rvc_root, tmpdir)
    else:
        orig_path = args.orig_vocal
    orig_hi = rd(orig_path, SR)
    print('[0] orig vocal %.1fs' % (len(orig_hi) / SR), flush=True)
    t_all = time.time()
    timing = {}

    # 1) GAME 音符
    if args.notes_cache:
        notes = json.load(open(args.notes_cache, encoding='utf8'))
        print('[1] reuse %d notes' % len(notes), flush=True)
    else:
        gm = find_game_model(args.game_model)
        _t = time.time()
        g = GameExtractor(gm)
        notes = g.extract(rd(orig_path, g.sr), lang=args.lang,
                          trim_silence=args.trim_silence)
        timing['game_sec'] = round(time.time() - _t, 1)
        print('[1] %d notes (%.1fs)' % (len(notes), timing['game_sec']), flush=True)

    # 2) 翻唱 F0
    cov_sr = int(sf.info(args.cover).samplerate)
    cover_hi = rd(args.cover, SR)
    _t = time.time()
    f0 = estimate_cover_f0(rd(args.cover, SR16), rvc_root, args.device, args.f0_chunk)
    timing['f0_sec'] = round(time.time() - _t, 1)
    print('[2] cover f0 coverage %.0f%% (sr=%d, %.1fs)'
          % (100 * (f0 > 0).mean(), cov_sr, timing['f0_sec']), flush=True)

    # 3) 仲裁
    _t = time.time()
    decisions, tgt_f0, meta = analyse_and_calibrate(orig_hi, cover_hi, f0, notes, args)
    timing['analyse_sec'] = round(time.time() - _t, 1)
    fixes = [d for d in decisions if d['act'] == 'fix']
    print('[3] note fixes %d / judged %d' % (len(fixes), len(decisions)), flush=True)
    print('[4] intra-note dezip %d segs' % meta['dezip_segments'], flush=True)

    info = {
        'inputs': {'cover': args.cover, 'orig': orig_path, 'lang': args.lang},
        'notes': len(notes),
        'decided': len(decisions),
        'fixed': fixes,
        'skipped_summary': {},
        'dezip_segments': meta['dezip_segments'],
        'timing': timing,
        'params': {k: getattr(args, k) for k in (
            'pitch_tol', 'max_shift', 'min_note', 'min_support', 'support_ratio',
            'cover_peak', 'dezip_tol', 'protect')},
    }
    for d in decisions:
        if d['act'] == 'skip':
            info['skipped_summary'][d['why']] = info['skipped_summary'].get(d['why'], 0) + 1
    if args.save_notes:
        info['notes_data'] = notes

    if args.dry_run:
        info['dry_run'] = True
        if args.report:
            json.dump(info, open(args.report, 'w', encoding='utf8'),
                      ensure_ascii=False, indent=1)
            print('[5] dry-run report -> %s' % args.report, flush=True)
        timing['total_sec'] = round(time.time() - t_all, 1)
        return info

    # 5) PSOLA
    _t = time.time()
    out, diff, nblk = apply_psola(cover_hi, tgt_f0, f0, meta['protects'], args)
    timing['psola_sec'] = round(time.time() - _t, 1)
    if cov_sr != SR:
        import librosa
        out = librosa.resample(out, orig_sr=SR, target_sr=cov_sr)
    sf.write(args.out, out, cov_sr, subtype='FLOAT')
    pct = 100 * float((diff > 25).mean())
    info['psola_blocks'] = nblk
    info['changed_frames_pct'] = round(pct, 2)
    info['in_sr'] = cov_sr
    print('[5] psola blocks=%d changed=%.2f%% (%.1fs) -> %s'
          % (nblk, pct, timing['psola_sec'], args.out), flush=True)

    if args.report:
        json.dump(info, open(args.report, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
        print('[6] report -> %s' % args.report, flush=True)

    if tmpdir:
        shutil.rmtree(tmpdir, ignore_errors=True)
    timing['total_sec'] = round(time.time() - t_all, 1)
    return info


if __name__ == '__main__':
    main()
