# -*- coding: utf-8 -*-
"""QC 补丁: 翻唱问题段的 F0 重合成修正 (RVC 声码器, 事后不碰波形)。

一张成品的修正分三层:
  [一线] QC 窗口 F0 注入重转换
      问题窗口 -> 目标 F0 = 原唱共识(RMVPE ∩ pyworld 一致帧)
                           / 伴奏泄漏主唱 / 轮廓搜索借用相似旋律声段
               -> 源段 RVC 重转换(注入目标 F0) -> 有声验证 -> 通过才采纳
  [一线] 闭嘴长段营救: 翻唱失声段同样走 F0 注入重转换, 通过则用翻唱自己的声音接管
  [二线] 原曲补洞兜底: 一线修复后仍失声的段, 用未分离原曲填补

目标 F0 来源(逐窗口配置, 见 songs.json 的 window_src):
  consensus: 原唱共识(两种 extractor 一致帧, 声段内中值平滑), 强制只用共识帧,
             覆盖不足也不做轮廓搜索 —— 听感最稳, 默认推荐(鸟之诗判据)
  lead_ins:  伴奏轨窄带峰追踪, 适用场景需自行确认(确认不是伴奏恒定 pad)
  不填 + 覆盖>=55%: 原唱共识; 覆盖<55%: 自动轮廓搜索 contour_fill
             全曲找时长/轮廓/边界最相似的声段借用其绝对 F0(适合旋律重复歌曲)

显存: 禁用 CUDA graph 缓存 + 分段推理 + 阶段间释放, 防长时满载触发驱动 TDR。

用法:
  runtime/python.exe qc_f0patch.py <song_key>
song_key 对应 songs.json 中的条目。
"""
import os, sys, types, json
os.environ['RVC_CUDA_GRAPH'] = '0'   # 必须在导入 RVC 之前
import numpy as np, soundfile as sf, librosa, pyworld

# ---- 路径: 相对脚本定位 RVC 根 (脚本位于 RVC 根的 qc_patch/ 子目录) ----
def _find_rvc_root():
    d = os.path.dirname(os.path.abspath(__file__))
    for cand in (d, os.path.dirname(d)):
        if os.path.isdir(os.path.join(cand, 'infer')) or \
           os.path.isfile(os.path.join(cand, 'bridge.py')):
            return cand
    return os.path.dirname(d)

RVC = _find_rvc_root()
BD  = os.path.join(RVC, 'bridge_out')
OUT = os.path.join(RVC, 'qc_out')
os.makedirs(OUT, exist_ok=True)
CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'songs.json')

SR16, HOP, SR = 16000, 160, 44100
MARGIN = 4.0              # 重转换段在窗口两侧的余量(秒)
XFADE = 0.15              # 拼回交叉淡化长度(秒)
RESCUE_MERGE_GAP = 2.0    # 闭嘴长段: 段间距小于此值合并为一个窗口
RESCUE_MAX_LEN = 18.0     # 营救窗口上限(秒)
LONG_SEG_SEC = 0.4        # 长闭嘴段阈值(短段直接走兜底)
VERIFY_VOICED = 0.40      # 营救验证: 段内有声帧占比阈值

os.chdir(RVC)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qc_gpu_guard import safe_infer, release, GPUMonitor
sys.path.insert(0, RVC)
os.environ.setdefault('weight_root', 'assets/weights')
os.environ.setdefault('index_root', 'logs')
os.environ.setdefault('rmvpe_root', 'assets/rmvpe')
sys.modules.setdefault('webui', types.ModuleType('webui'))


def load_songs():
    """读取 songs.json, 相对路径拼到 RVC 根, windows 转回浮点元组。"""
    with open(CFG_PATH, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    songs = {}
    for key, c in raw.items():
        if key.startswith('_'):
            continue
        cfg = dict(c)
        for k in ('cover', 'ins', 'orig_voc', 'raw', 'final'):
            v = cfg.get(k, '')
            if v and not os.path.isabs(v):
                cfg[k] = os.path.join(RVC, v)
        cfg['windows'] = [tuple(w) for w in cfg.get('windows', [])]
        ws = {}
        for k, v in c.get('window_src', {}).items():
            a, b = k.split('-')
            ws[(float(a), float(b))] = v
        cfg['window_src'] = ws
        songs[key] = cfg
    return songs


def rd(p, sr=SR):
    x, s = sf.read(p, dtype='float32', always_2d=True); x = x.mean(1)
    if s != sr: x = librosa.resample(x, orig_sr=s, target_sr=sr)
    return x


def consensus_f0(orig16, rmvpe):
    """原唱共识 F0: RMVPE 与 pyworld 一致(|偏差|<100 音分)帧取几何均值, 声段内中值平滑。"""
    fo_r = safe_infer(rmvpe, orig16, thred=0.03)
    o64 = np.ascontiguousarray(orig16.astype(np.float64))
    fo_p, _ = pyworld.harvest(o64, SR16, f0_floor=60, f0_ceil=800,
                              frame_period=HOP/SR16*1000)
    fo_p = np.asarray(fo_p[:len(fo_r)])
    both = (fo_r > 0) & (fo_p > 0)
    c = np.zeros(len(fo_r))
    c[both] = 1200*np.log2(fo_r[both]/fo_p[both])
    TGT = np.where(both & (np.abs(c) < 100),
                   np.sqrt(np.maximum(fo_r, 1)*np.maximum(fo_p, 1)), 0.0)
    sm = TGT.copy(); i = 0
    while i < len(sm):
        if sm[i] <= 0: i += 1; continue
        j = i
        while j < len(sm) and sm[j] > 0: j += 1
        if j-i >= 5:
            seg = sm[i:j]
            sm[i:j] = np.median(np.lib.stride_tricks.sliding_window_view(
                np.pad(seg, 2, mode='edge'), 5), axis=1)
        i = j
    return sm


def contour_fill(TGT, w0, w1, ORIG_F0=None, exclusion=2.0):
    """窗口共识覆盖不足时: 全曲搜索相似旋律声段, 借用其绝对 F0。
    v2 修复: 候选池改用原唱人声RMVPE连续段(共识F0覆盖低会把相似段切碎, 导致选错),
    并加绝对音高硬约束(候选音高须与目标上下文音高接近±200¢),
    否则会出现借用段音高比目标高4-5半音、重转换唱成低八度的问题。"""
    N = len(TGT); a = int(w0*SR16/HOP); b = int(w1*SR16/HOP)
    need = b - a
    ref = TGT[a:b]; ref = ref[ref > 0]
    ctx = np.concatenate([TGT[max(0, a-int(2*SR16/HOP)):a], TGT[b:b+int(2*SR16/HOP)]])
    ctx = ctx[ctx > 0]
    ctx_m = float(np.median(ctx)) if len(ctx) else (float(np.median(ref)) if len(ref) else 0.0)
    pool = ORIG_F0 if ORIG_F0 is not None else TGT   # 候选池用原唱人声F0
    cands = []; i = 0
    ex = int(exclusion*SR16/HOP)
    while i < N:
        if pool[i] <= 0: i += 1; continue
        j = i
        while j < N and pool[j] > 0: j += 1
        if j-i >= 5 and not (i < b+ex and j > a-ex):
            cands.append((i, j))
        i = j
    r = np.interp(np.linspace(0,1,32), np.linspace(0,1,len(ref)), ref) if len(ref)>=10 else None
    best, bs = None, 1e9
    for (i, j) in cands:
        dur_ratio = (j-i)/max(1, need)
        if not (0.4 <= dur_ratio <= 2.5): continue
        # 轮廓: 优先共识帧, 缺口用原唱人声F0补
        seg_t = TGT[i:j].astype(float); seg_o = pool[i:j].astype(float)
        seg = np.where(seg_t > 0, seg_t, seg_o)
        seg = seg[seg > 0]
        if len(seg) < 10: continue
        segmed = float(np.median(seg))
        # 硬约束: 候选音高须接近目标上下文(±200¢)
        if ctx_m > 0 and abs(1200*np.log2(segmed/ctx_m)) > 200: continue
        s = abs(np.log(dur_ratio))
        if r is not None:
            q = np.interp(np.linspace(0,1,32), np.linspace(0,1,len(seg)), seg)
            s += -np.corrcoef(np.log(r), np.log(q))[0,1]
        if ctx_m > 0:
            s += abs(np.log2(seg[0]/ctx_m))*0.5 + abs(np.log2(seg[-1]/ctx_m))*0.5
        if s < bs: bs, best = s, (i, j)
    if best is None: return ref if len(ref) else np.zeros(need)
    i, j = best
    seg_t = TGT[i:j].astype(float); seg_o = pool[i:j].astype(float)
    seg = np.where(seg_t > 0, seg_t, seg_o)
    idx = np.where(seg > 0)[0]
    seg = seg[idx[0]:idx[-1]+1]
    id2 = np.where(seg > 0)[0]
    seg = np.interp(np.arange(len(seg)), id2, seg[id2])
    out = np.interp(np.linspace(0, need-1, need), np.linspace(0, len(seg)-1, len(seg)), seg)
    print('    [轮廓搜索] 借用 %.1f-%.1fs 声段(F0 %.0f-%.0fHz, 目标上下文%.0fHz) score=%.2f' % (
        i*HOP/SR16, j*HOP/SR16, seg.min(), seg.max(), ctx_m, bs), flush=True)
    return out


def lead_f0_curve(ins44, sr=SR):
    """伴奏轨泄漏主唱 F0(420-530Hz 窄带峰追踪)。峰强度不足处为 0, 保持 0 跳过注入。"""
    n_fft, hop = 8192, 160
    S = np.abs(librosa.stft(ins44, n_fft=n_fft, hop_length=hop))**2
    fr = np.fft.rfftfreq(n_fft, 1/sr)
    band = np.where((fr >= 420) & (fr <= 530))[0]
    Sb = S[band]
    pk = np.argmax(Sb, axis=0)
    pf = fr[band][pk]
    strg = Sb[pk, np.arange(Sb.shape[1])] / (np.median(Sb, axis=0) + 1e-12)
    med = np.median(pf[(pf > 0)])
    t_stft = np.arange(S.shape[1]) * hop / sr
    good = (strg > 10) & (np.abs(1200*np.log2(np.maximum(pf, 1)/med)) < 150)
    N16 = int(t_stft[-1] * SR16 / HOP) + 1
    out = np.zeros(N16)
    idx = np.clip((np.arange(N16) * HOP / SR16 * sr / hop).astype(int), 0, len(pf)-1)
    out[good[idx]] = pf[idx][good[idx]]
    i = 0
    while i < len(out):
        if out[i] <= 0: i += 1; continue
        j = i
        while j < len(out) and out[j] > 0: j += 1
        if j-i >= 5:
            seg = out[i:j]
            out[i:j] = np.median(np.lib.stride_tricks.sliding_window_view(
                np.pad(seg, 2, mode='edge'), 5), axis=1)
        i = j
    return out


def merge_frames(mask, min_frames, gap_merge=0):
    """bool 帧序列 -> [(a,b)] 帧区间; gap_merge>0 时合并间距<=gap_merge 的区间。"""
    segs = []; i = 0
    while i < len(mask):
        if not mask[i]: i += 1; continue
        j = i
        while j < len(mask) and mask[j]: j += 1
        if j-i >= min_frames: segs.append([i, j])
        i = j
    if gap_merge > 0:
        out = []
        for s in segs:
            if out and s[0]-out[-1][1] <= gap_merge: out[-1][1] = s[1]
            else: out.append(s)
        return out
    return segs


def main():
    songs = load_songs()
    key = sys.argv[1] if len(sys.argv) > 1 else next(iter(songs))
    sys.argv = [sys.argv[0]]   # RVC 内部 argparse 会解析残余 argv
    cfg = songs[key]
    print('=== QC 补丁: %s, 窗口 %s ===' % (key, cfg['windows']), flush=True)
    mon = GPUMonitor(log_path=os.path.join(OUT, '_gpu_monitor.log'), interval=5).start()

    from infer.rmvpe import RMVPE
    _m = RMVPE('assets/rmvpe/rmvpe.pt', is_half=False, device='cuda')
    orig16 = rd(cfg['orig_voc'], SR16)
    TGT = consensus_f0(orig16, _m)
    np.save(os.path.join(OUT, '_f0_target_%s.npy' % key), TGT)
    # 原唱人声RMVPE: 供 contour_fill 构造候选池(共识F0覆盖低会切碎相似段)
    ORIG_F0 = np.asarray(safe_infer(_m, orig16, thred=0.03))

    wsrc = cfg.get('window_src', {})
    fills = {}
    for w0, w1 in cfg['windows']:
        a = int(w0*SR16/HOP); b = int(w1*SR16/HOP)
        src = wsrc.get((w0, w1))
        if src == 'lead_ins':
            LEAD = lead_f0_curve(rd(cfg['ins']))
            fills[(w0, w1)] = LEAD[a:b].copy()
            print('  窗口 %.1f-%.1fs F0 来源=伴奏泄漏主唱, 覆盖 %.0f%% 中位F0=%.0fHz'
                  % (w0, w1, 100*(LEAD[a:b] > 0).mean(),
                     np.median(LEAD[a:b][LEAD[a:b] > 0]) if (LEAD[a:b] > 0).any() else 0), flush=True)
            continue
        if src == 'consensus':
            # 鸟之诗判据: 强制只用原唱共识帧, 覆盖不足也不做轮廓搜索,
            # 非共识帧保持 RVC 自带 F0(跳过注入)。这是听感确认最稳的判据。
            fills[(w0, w1)] = None
            print('  窗口 %.1f-%.1fs F0 来源=原唱共识(鸟之诗判据, 不轮廓搜索), 覆盖 %.0f%%'
                  % (w0, w1, 100*(TGT[a:b] > 0).mean()), flush=True)
            continue
        cov = (TGT[a:b] > 0).mean()
        if cov >= 0.55:
            fills[(w0, w1)] = None
            print('  窗口 %.1f-%.1fs 共识覆盖 %.0f%%, 直接用原唱共识' % (w0, w1, cov*100), flush=True)
        else:
            fills[(w0, w1)] = contour_fill(TGT, w0, w1, ORIG_F0)
            print('  窗口 %.1f-%.1fs 共识覆盖 %.0f%%, 轮廓搜索补全' % (w0, w1, cov*100), flush=True)

    from configs.config import Config
    from infer.vc.modules import VC
    cfgv = Config(); vc = VC(cfgv); vc.get_vc('mako.pth')
    orig_get_f0 = vc.pipeline.get_f0
    pad_frames = vc.pipeline.t_pad // HOP
    f0_min = 1127*np.log(1+50/700); f0_max = 1127*np.log(1+1100/700)

    def make_patched_get_f0(w0, w1, fill, s0):
        def patched(x, p_len, f0_up_key, f0_method):
            _, f0bak = orig_get_f0(x, p_len, f0_up_key, f0_method)
            inj = f0bak.copy()
            for i in range(p_len):
                j = i - pad_frames
                t_abs = s0 + j*HOP/SR16
                if w0 <= t_abs <= w1:
                    k = int(round(t_abs*SR16/HOP))
                    if fill is not None:
                        tgt = fill[max(0, min(len(fill)-1, k - int(w0*SR16/HOP)))]
                    else:
                        tgt = TGT[k] if 0 <= k < len(TGT) else 0
                    if tgt > 0:
                        inj[i] = tgt*(2**(f0_up_key/12))
            fm = 1127*np.log1p(inj/700)
            fm[fm > 0] = (fm[fm > 0]-f0_min)*254/(f0_max-f0_min)+1
            fm[fm <= 1] = 1; fm[fm > 255] = 255
            return np.rint(fm).astype(np.int32), inj.astype(np.float32)
        return patched

    def reconvert(w0, w1, fill, src44=None):
        """F0 注入重转换 [w0,w1] (两侧 MARGIN 余量), 返回(输出44.1k, 段起点s0)。"""
        s0, s1 = max(0.0, w0 - MARGIN), min(w1 + MARGIN, len(src44)/SR)
        seg = src44[int(s0*SR):int(s1*SR)]
        if len(seg) < int(1.0*SR):
            return None, s0
        sf.write(os.path.join(OUT, '_seg.wav'), seg, SR)
        vc.pipeline.get_f0 = make_patched_get_f0(w0, w1, fill, s0)
        try:
            info, out = vc.vc_single(0, os.path.join(OUT, '_seg.wav'), 0, 'rmvpe', '', 0.5, 0, 0.33, 0.33)
        finally:
            vc.pipeline.get_f0 = orig_get_f0
            release(vc)
        if out is None or out[0] is None:
            print('    [reconvert %.1f-%.1fs] 失败: %s' % (w0, w1, str(info)[-200:].replace(chr(10), ' | ')), flush=True)
            return None, s0
        sr_out, data = out; data = np.asarray(data)
        if data.dtype != np.float32: data = data.astype(np.float32)/32768.0
        if sr_out != SR: data = librosa.resample(data, orig_sr=int(sr_out), target_sr=SR)
        return data, s0

    def splice(cover, rep, w0, w1, s0):
        """交叉淡化把 rep(段起点 s0) 拼回 cover 的 [w0,w1]。"""
        a = int(w0*SR); b = int(w1*SR); ca = int((w0-s0)*SR)
        rep_seg = rep[ca:ca + (b-a)]
        if len(rep_seg) < b-a: return False
        L = len(rep_seg); f = min(int(XFADE*SR), L//3)
        w = np.ones(L); ramp = np.sin(np.linspace(0, np.pi/2, f))**2
        w[:f] = ramp; w[-f:] = ramp[::-1]
        cover[a:b] = rep_seg*w + cover[a:b]*(1-w)
        return True

    def voiced_ratio(x44, s0, t0, t1):
        """x44 为段相对时间轴(起点 s0); 检测绝对时间 [t0,t1] 内有声帧占比。"""
        a = int((t0-s0)*SR); b = int((t1-s0)*SR)
        if b <= a: return 1.0
        seg = x44[max(0, a):b]
        if len(seg) < int(0.1*SR): return 0.0
        x16 = librosa.resample(seg, orig_sr=SR, target_sr=SR16)
        fc = safe_infer(_m, x16, thred=0.03, verbose=False)
        return float((fc > 0).mean())

    cover0 = rd(cfg['cover'])
    cover = cover0.copy()
    src_name = os.path.basename(cfg['orig_voc']).replace('_patch_orig', '_vocal')
    src44 = rd(os.path.join(BD, src_name))

    for (w0, w1) in cfg['windows']:
        data, s0 = reconvert(w0, w1, fills[(w0, w1)], src44)
        if data is None: continue
        vr = voiced_ratio(data, s0, w0, w1)
        if vr >= VERIFY_VOICED:
            splice(cover, data, w0, w1, s0)
            print('  [QC 窗口 %.1f-%.1fs] 重转换通过(有声%.0f%%), 采纳' % (w0, w1, vr*100), flush=True)
        else:
            print('  [QC 窗口 %.1f-%.1fs] 重转换失败(有声%.0f%%), 回退原样, 交给二线兜底' % (
                w0, w1, vr*100), flush=True)

    cov16 = rd(cfg['cover'], SR16); o16 = rd(cfg['orig_voc'], SR16)
    L2 = min(len(cov16), len(o16)); cov16, o16 = cov16[:L2], o16[:L2]
    fc0 = safe_infer(_m, cov16, thred=0.03)
    rc = librosa.feature.rms(y=cov16, frame_length=1024, hop_length=HOP).squeeze()
    ro = librosa.feature.rms(y=o16, frame_length=1024, hop_length=HOP).squeeze()
    L3 = min(len(fc0), len(rc), len(ro)); fc0, rc, ro = fc0[:L3], rc[:L3], ro[:L3]
    mask0 = (fc0 <= 0) & (rc <= 0.45*ro)
    long_segs = [(s, e) for s, e in merge_frames(mask0, min_frames=2)
                 if (e-s)*HOP/SR16 >= LONG_SEG_SEC]
    rescue_fail = []
    if long_segs:
        wins = []
        for s, e in long_segs:
            if wins and (s-wins[-1][1])*HOP/SR16 <= RESCUE_MERGE_GAP: wins[-1][1] = e
            else: wins.append([s, e])
        split = []
        for s, e in wins:
            cur = s
            while (e-cur)*HOP/SR16 > RESCUE_MAX_LEN:
                nxt = cur + int(RESCUE_MAX_LEN*SR16/HOP)
                split.append([cur, nxt]); cur = nxt
            split.append([cur, e])
        print('=== 闭嘴长段: %d 段 -> %d 营救窗口 ===' % (len(long_segs), len(split)), flush=True)
        rescued_ok = []
        for s, e in split:
            w0 = s*HOP/SR16; w1 = e*HOP/SR16
            a = s; b = e
            covg = (TGT[a:b] > 0).mean()
            fill = None if covg >= 0.55 else contour_fill(TGT, w0, w1, ORIG_F0)
            data, s0 = reconvert(w0, w1, fill, src44)
            if data is None:
                rescue_fail.append((s, e)); continue
            good = True
            for ls, le in long_segs:
                if ls < e and le > s:
                    t0 = max(ls, s)*HOP/SR16; t1 = min(le, e)*HOP/SR16
                    if voiced_ratio(data, s0, t0, t1) < VERIFY_VOICED: good = False; break
            if good:
                splice(cover, data, w0, w1, s0)
                rescued_ok.append((s, e))
                print('  [营救 %.1f-%.1fs] 通过, 翻唱自己的声音接管' % (w0, w1), flush=True)
            else:
                rescue_fail.append((s, e))
                print('  [营救 %.1f-%.1fs] 验证失败, 交给二线兜底' % (w0, w1), flush=True)
    else:
        rescued_ok = []
        print('=== 无闭嘴长段, 跳过营救 ===', flush=True)

    sf.write(os.path.join(OUT, 'qc_vocal_%s.wav' % key), cover.astype(np.float32), SR)
    release()

    cover16b = librosa.resample(cover, orig_sr=SR, target_sr=SR16)[:L2]
    fc1 = safe_infer(_m, cover16b, thred=0.03)
    rc1 = librosa.feature.rms(y=cover16b, frame_length=1024, hop_length=HOP).squeeze()
    L4 = min(len(fc1), len(rc1), len(ro)); fc1, rc1 = fc1[:L4], rc1[:L4]
    mask1 = (fc1 <= 0) & (rc1 <= 0.45*ro)
    segs = merge_frames(mask1, min_frames=2)
    rescued_frames = np.zeros(L2, dtype=bool)
    for s, e in rescued_ok:
        rescued_frames[s:e] = True
    fill_segs = []
    for s, e in segs:
        if rescued_frames[s:e].mean() > 0.7: continue
        fill_segs.append((s, e))
    n_short = sum(1 for s, e in fill_segs if (e-s)*HOP/SR16 < LONG_SEG_SEC)
    print('=== 二线兜底: 原曲补洞 %d 段(短段%d, 长段%d) ===' % (
        len(fill_segs), n_short, len(fill_segs)-n_short), flush=True)

    ins = rd(cfg['ins']); raw = rd(cfg['raw']); origv = rd(cfg['orig_voc'])
    L = min(len(cover), len(ins), len(raw), len(origv))
    cover, ins, raw, origv = cover[:L], ins[:L], raw[:L], origv[:L]
    freqs = np.fft.rfftfreq(8192, 1/SR)
    def bell(f, lo, hi):
        w = np.zeros_like(f); w[(f >= lo)&(f <= hi)] = 1.0
        if lo > freqs[1]:
            mm = (f > lo/2)&(f < lo); w[mm] = 0.5*(1-np.cos(np.pi*(f[mm]-lo/2)/(lo/2)))
        mm = (f > hi)&(f < hi*2); w[mm] = 0.5*(1+np.cos(np.pi*(f[mm]-hi)/hi)); return w
    g = 1.2
    eq = 10**((g*bell(freqs,250,800)-g*bell(freqs,1400,4200))/20.0)
    S = librosa.stft(cover, n_fft=8192, hop_length=2048)
    eqd = librosa.istft(S*eq[:, None], hop_length=2048, length=L)
    eqd = eqd/(np.abs(eqd).max()+1e-9)*(np.abs(cover).max()+1e-9)
    base = 0.9744*eqd + 0.995*ins
    fixed = base.copy()
    for s, e in fill_segs:
        aa = int(s*HOP*SR/SR16); bb = int(e*HOP*SR/SR16)
        aa = max(0, min(aa, len(base))); bb = max(0, min(bb, len(base)))
        if bb <= aa: continue
        Ls = bb-aa; fade = min(int(0.035*SR), int(0.45*Ls)); fade = max(1, fade)
        wc = np.ones(Ls); wo = np.zeros(Ls)
        if 2*fade < Ls:
            t = np.linspace(0, np.pi/2, fade)
            wc[:fade] = np.cos(t); wo[:fade] = np.sin(t)
            wc[Ls-fade:] = np.cos(t)[::-1]; wo[Ls-fade:] = np.sin(t)[::-1]
        else:
            half = Ls//2
            t1 = np.linspace(0, np.pi/2, max(1, half)); t2 = np.linspace(0, np.pi/2, max(1, Ls-half))
            wc[:len(t1)] = np.cos(t1); wo[:len(t1)] = np.sin(t1)
            wc[len(t1):] = np.cos(t2)[::-1]; wo[len(t1):] = np.sin(t2)[::-1]
        fixed[aa:bb] = base[aa:bb]*wc + raw[aa:bb]*wo
    fixed = fixed/(np.abs(fixed).max()+1e-9)*0.95
    sf.write(cfg['final'], fixed.astype(np.float32), SR)
    stats = mon.stop()
    print('[FINAL]', cfg['final'], '%.1fs' % (len(fixed)/SR), flush=True)
    print('[GPU 守护] 峰值显存 %.0fMB / 峰值温度 %.0fC / 超阈值警告 %d 次' %
          (stats['peak_vram_mb'], stats['peak_temp_c'], stats['warnings']), flush=True)
    json.dump(dict(
        qc_windows={('%g-%g' % w): ('adopted' if voiced_ratio(cover, 0.0, w[0], w[1]) >= VERIFY_VOICED else 'fallback')
                    for w in cfg['windows']},
        long_segs=[[s*HOP/SR16, e*HOP/SR16] for s, e in long_segs],
        rescue_fail=[[s*HOP/SR16, e*HOP/SR16] for s, e in rescue_fail],
        fill_segs=[[s*HOP/SR16, e*HOP/SR16] for s, e in fill_segs]),
        open(os.path.join(OUT, 'qc_report_%s.json' % key), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

if __name__ == '__main__':
    main()
