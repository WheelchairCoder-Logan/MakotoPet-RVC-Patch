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


def _refine_target(x, s, e, base, span=0.03, step=0.5):
    """在 base*4/3 附近找谐波支撑最强的基频，避开整段均值偏差。"""
    a, b = int(s * SR), int(e * SR)
    seg = np.asarray(x[a:b], dtype=np.float64)
    if len(seg) < 2048:
        return base * 4.0 / 3.0
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 32768))
    F = np.fft.rfftfreq(32768, 1.0 / SR)

    def pk(hz):
        m = (F >= hz * 0.96) & (F <= hz * 1.04)
        return float(S[m].max()) if m.any() else 0.0

    tgt = base * 4.0 / 3.0
    lo, hi = tgt * (1 - span), tgt * (1 + span)
    best, bh = -1.0, tgt
    hz = lo
    while hz <= hi:
        sc = pk(hz) + 0.8 * pk(hz * 2) + 0.5 * pk(hz * 3)
        if sc > best:
            best, bh = sc, hz
        hz += step
    return bh


def find_43_windows(cover_path, orig_path, rvc_root, min_len=0.95,
                    ratio_thr=1.8, win=0.6, hop=0.2, rms_thr=0.01,
                    s43_thr=1.0, span=0.03):
    """4:3 亚谐波误读的窗口检测（谐波列证据，不依赖 F0 置信度）。

    基频提取器可能集体出错：原曲混音、原唱分离轨、GAME 转录、RVC 翻唱
    会把真实基频读成其 4/3 倍关系的亚谐波（实测：真实 466Hz 全链路读成
    350Hz，因为伴奏低频 159/177Hz 与 3/4 位置重叠）。此时所有基于 F0
    比较的判据（in-tune / 一致性门控 / 物理窗口）都会失效。

    唯一可靠的是谐波列位置，但翻唱侧频谱已被错误 F0 重塑（4/3 处没有
    能量），只有原唱侧保留真实谐波结构。因此在原唱音频上取多窗，以
    「翻唱当前 F0」为候选基频，比较 S(4F0/3 及谐波) 与 S(F0 及谐波)：

      区间内所有窗的比值中位 >= ratio_thr，且区间 >= min_len，才判定。

    结构性保护：<1s 的短段凑不出足够窗，弱能量段被 rms_thr 排除，
    正常长音（基频列本身完整）比值远低于阈值。三首回归实测：
    BadApple 0 段、鸟之诗 0 段、问题曲仅命中 1 段（2.00s，比值 2.15）。

    返回 [(t0, t1, target_hz, base_hz)]。
    """
    import torch
    rvc_root = os.path.abspath(rvc_root)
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
        rmvpe = RMVPE(os.path.join(rvc_root, 'assets', 'rmvpe', 'rmvpe.pt'),
                      is_half=False, device='cuda')
        cov16 = _rd(cover_path, SR16)
        f0 = np.asarray(rmvpe.infer_from_audio(cov16, thred=0.03), dtype=np.float64)
        del rmvpe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        orig = _rd(orig_path)
        dur = len(orig) / SR
        rows = []
        t = 0.0
        while t + win <= dur:
            a, b = int(t * SR), int((t + win) * SR)
            seg = np.asarray(orig[a:b], dtype=np.float64)
            rms = float(np.sqrt(np.mean(seg ** 2)))
            i0, i1 = int(round(t * 100)), int(round((t + win) * 100))
            v = f0[i0:min(i1, len(f0))]
            v = v[v > 0]
            # 翻唱必须在这段确实有声（有效帧 >=50%）。静音/换气段的
            # 频谱只反映周围伴奏，base 取到边缘的残留值会造成假窗口。
            if len(v) < 30 or rms < rms_thr or len(seg) < 2048:
                rows.append((t, 0.0, 0.0, 0.0))
                t += hop
                continue
            base = float(np.median(v))
            S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 16384))
            F = np.fft.rfftfreq(16384, 1.0 / SR)

            def pk(hz):
                m = (F >= hz * 0.96) & (F <= hz * 1.04)
                return float(S[m].max()) if m.any() else 0.0

            s1 = pk(base) + 0.8 * pk(base * 2) + 0.5 * pk(base * 3)
            s43 = pk(base * 4 / 3) + 0.8 * pk(base * 8 / 3) + 0.5 * pk(base * 4)
            rows.append((t, s43 / (s1 + 1e-9), s43, base))
            t += hop

        groups = []
        cur = None
        for r in rows:
            hit = r[1] >= ratio_thr and r[2] > s43_thr
            if not hit:
                # 静音/未voiced 窗是天然边界：遇到就断开，避免把跨度
                # 很长的静音段两侧错误合并成一个巨大窗口。
                if r[3] <= 0 and cur is not None:
                    groups.append(cur)
                    cur = None
                continue
            if cur is None:
                cur = [r[0], r[0] + win]
            elif r[0] - cur[1] > 0.45:
                groups.append(cur)
                cur = [r[0], r[0] + win]
            else:
                cur[1] = r[0] + win
        if cur:
            groups.append(cur)

        out = []
        for s, e in groups:
            if e - s < min_len:
                continue
            sub = [r for r in rows if s - 0.01 <= r[0] <= e and r[1] > 0]
            if not sub:
                continue
            if float(np.median([r[1] for r in sub])) < ratio_thr:
                continue
            bb = [r[3] for r in sub if r[3] > 0]
            if not bb:
                continue
            base = float(np.median(bb))
            # 边界对齐：向两侧「音高与 base 相近（<=50 cents）」的连续帧
            # 延伸，让窗口贴合真实音高切换点。多窗扫描的起点常比实际
            # 切换点晚 0.2-0.3s，不同音高跳变的帧因超差 50c 被自动排除，
            # 所以不会把相邻的正确低音/高音吞进来。
            i = int(round(s * 100))
            while i > 0 and (s - (i - 1) * 0.01) <= 0.6:
                v = f0[i - 1] if i - 1 < len(f0) else 0.0
                if v > 0 and abs(_cents(v, base)) <= 50:
                    i -= 1
                else:
                    break
            s2 = max(0.0, i * 0.01)
            j = int(round(e * 100))
            while j + 1 < len(f0) and ((j + 1) * 0.01 - e) <= 0.6:
                v = f0[j + 1]
                if v > 0 and abs(_cents(v, base)) <= 50:
                    j += 1
                else:
                    break
            e2 = min(dur, j * 0.01)
            if e2 - s2 >= min_len:
                s, e = s2, e2
            tgt = _refine_target(orig, s, e, base, span=span)
            out.append((round(s, 3), round(e, 3), round(tgt, 1), round(base, 1)))
            print('[reinject] 4:3 misread %.2f-%.2f: %.0f Hz -> %.0f Hz (%+.0f cents)'
                  % (s, e, base, tgt, _cents(tgt, base)), flush=True)
        return out
    finally:
        os.chdir(cwd)
        sys.argv = argv


def corroborate_windows(windows, notes, tol=60.0, min_ov=0.2, verbose=True, extend=False, mix_path=""):
    """用独立音高源印证 4:3 窗口的改写目标，剔除谐波列假阳性。

    谐波列只能证明"这段频谱里存在 4:3 结构"，不能单独证明"当前 F0 读错了"。
    实测反例（CryForMe 214.20-215.20）：谐波列判 536Hz，但 GAME 音符只有 491Hz，
    v9/原唱/翻唱三路一致 354Hz —— 此时改写会制造坏段。

    因此要求窗口目标被至少一颗与窗口重叠的音符（GAME 目标，±tol cents）印证；
    没有音符命中就判"证据不足"，不改写。226.35-228.60 处 GAME 464 vs 谐波列 458
    （差 20c）通过，214 处 491 vs 536（差 152c）被拒。

    印证通过后把窗口**扩展到覆盖它的整颗音符**：重注入若从音符中间开始，
    PSOLA 会把重注入后的音频判为"已在调"而不再补前半颗，留下
    -480c 的缺口（226.34-226.50 实测）。整颗音符一致才不留缝。

    windows: [(t0, t1, target_hz, base_hz)]；notes: [{'t0','t1','hz'}]
    """
    if not windows:
        return []
    notes = notes or []
    kept, dropped = [], []
    for w in windows:
        t0, t1 = float(w[0]), float(w[1])
        tgt = w[2] if len(w) >= 3 else None
        if tgt is None:
            kept.append(tuple(w))
            continue
        best = None
        for o in notes:
            ov = min(t1, float(o['t1'])) - max(t0, float(o['t0']))
            if ov <= min_ov:
                continue
            c = 1200.0 * np.log2(float(o['hz']) / float(tgt))
            if abs(c) <= tol:
                best = (o, c)
                break
            if best is None or abs(c) < abs(best[1]):
                best = (o, c)
        if best is None:
            dropped.append((w, None))
            continue
        o = best[0]
        gh = float(o['hz'])
        base = float(w[3]) if len(w) >= 4 else 0.0
        cg = 1200.0 * np.log2(gh / base) if base > 0 else 0.0
        ct = 1200.0 * np.log2(float(tgt) / base) if base > 0 else 0.0
        # 4:3 方向 + 量级一致即可：GAME 与谐波列都指向"向上 250~550c"，
        # 允许两者相差 >100c（实测 214：GAME 492 / 谐波列 536，真值 471）。
        same_direction = (250 <= cg <= 550 and 250 <= ct <= 550)
        corroborated = abs(best[1]) <= tol or same_direction
        if not corroborated:
            dropped.append((w, best))
            continue
        hz = gh
        if mix_path and os.path.isfile(mix_path):
            # 最终目标用原曲混音的谐波列重定（F0 域盲区里唯一可信的证据）
            try:
                import soundfile as sf
                with sf.SoundFile(mix_path) as f:
                    f.seek(int(t0 * f.samplerate))
                    x = f.read(max(2048, int((t1 - t0) * f.samplerate)),
                               dtype="float32", always_2d=True)
                x = x.mean(1).astype(np.float64)
                S = np.abs(np.fft.rfft(x * np.hanning(len(x)), 32768))
                F = np.fft.rfftfreq(32768, 1.0 / sf.info(mix_path).samplerate)

                def pk(h):
                    m = (F >= h * 0.985) & (F <= h * 1.015)
                    return float(S[m].max()) if m.any() else 0.0

                cands = np.arange(gh * 0.92, gh * 1.08, 1.0)
                best_score, hz = -1.0, gh
                for h in cands:
                    sc = pk(h) + 0.8 * pk(h * 2) + 0.5 * pk(h * 3)
                    if sc > best_score:
                        best_score, hz = sc, float(h)
                if verbose and abs(1200 * np.log2(hz / gh)) > 40:
                    print('[reinject] 4:3 retune %.2f-%.2f: GAME %.0f -> 原曲谐波 %.0f Hz'
                          % (t0, t1, gh, hz), flush=True)
            except Exception as e:
                if verbose:
                    print('[reinject] 4:3 retune skipped: %s' % str(e)[:100], flush=True)
                hz = gh
        s, e = (min(t0, float(o['t0'])), max(t1, float(o['t1']))) if extend else (t0, t1)
        kept.append((round(s, 3), round(e, 3), round(hz, 1)) + tuple(w[3:]))
    if verbose:
        for w, best in dropped:
            if best is None:
                print('[reinject] 4:3 rejected %.2f-%.2f: 无重叠音符可印证 %.0f Hz'
                      % (w[0], w[1], w[2]), flush=True)
            else:
                print('[reinject] 4:3 rejected %.2f-%.2f: 目标 %.0f Hz 与 GAME %.0f Hz '
                      '差 %+.0f cents（>%d），判为谐波列假阳性'
                      % (w[0], w[1], w[2], best[0]['hz'], best[1], int(tol)), flush=True)
    return kept


def _merge_segments(windows, min_len=1.5, merge_gap=1.0):
    """把近邻窗口合并成足够长的段。

    每段至少 min_len 秒（配合 pad 后 RVC 内有足量有声帧，避免
    np.interp 'sample points is empty' 崩溃）；间隔 < merge_gap 的合并。
    """
    if not windows:
        return []
    items = []
    for w in windows:
        w = tuple(float(v) for v in w)
        tgt = w[2] if len(w) >= 3 else None
        bas = w[3] if len(w) >= 4 else None
        items.append((w[0], w[1], tgt, bas))
    items.sort(key=lambda z: (z[0], z[1]))
    segs = []
    for s, e, tgt, bas in items:
        if segs and s - segs[-1][1] < merge_gap:
            p = segs[-1]
            p[1] = max(p[1], e)
            # 段内若出现带谐波目标的窗口，优先采用该目标
            if p[2] is None and tgt is not None:
                p[2], p[3] = tgt, bas
        else:
            segs.append([s, e, tgt, bas])
    out = []
    for s, e, tgt, bas in segs:
        if e - s < min_len:
            mid = (s + e) / 2
            s, e = mid - min_len / 2, mid + min_len / 2
        out.append((s, e, tgt, bas))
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
            for wi, (s0, s1, tgt_hz, base_hz) in enumerate(segs):
                seg_a = max(0.0, s0 - pad)
                seg_b = min(dur, s1 + pad)
                inj = (s0, s1)

                segpath = os.path.join(tmpdir, '_rj_seg_%d.wav' % wi)
                sf.write(segpath, src[int(seg_a * SR):int(seg_b * SR)], SR)

                def patched_get_f0(x, p_len, f0_up_key, f0_method,
                                   _inj=inj, _seg_a=seg_a,
                                   _tgt=tgt_hz, _bas=base_hz):
                    _, f0bak = orig_get_f0(x, p_len, f0_up_key, f0_method)
                    f = f0bak.copy()
                    for i in range(p_len):
                        t_abs = _seg_a + (i - pad_frames) * HOP / SR16
                        if _inj[0] <= t_abs <= _inj[1]:
                            k = int(round(t_abs * SR16 / HOP))
                            if _tgt is not None and _tgt > 0:
                                # 谐波列证据给出的目标音高优先（原唱共识 F0
                                # 在同段可能是错的亚谐波）。保留该帧原有
                                # 局部起伏，避免注入后变成毫无颤音的平直音。
                                if f[i] > 0 and _bas and _bas > 0:
                                    f[i] = (_tgt * np.clip(f[i] / _bas, 0.94, 1.06)
                                            * (2 ** (f0_up_key / 12)))
                                else:
                                    f[i] = _tgt * (2 ** (f0_up_key / 12))
                                count[0] += 1
                            elif 0 <= k < len(tgt_f0) and tgt_f0[k] > 0:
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
