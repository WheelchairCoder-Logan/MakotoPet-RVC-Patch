# -*- coding: utf-8 -*-
"""QC 关卡: 翻唱成品与原唱自动对比, 输出问题区段报告供补丁消费。

三类检测:
  A 跑调: 双方 voiced 且 |cents(f0_orig/f0_cover)| > 阈值, 持续一段时间
  B 电音: 高音 voiced 帧(翻唱 F0>350Hz), 1-5kHz 功率谱平坦度异常规整且远低于原唱
  C 闭嘴: 原唱 voiced 且能量高, 翻唱 F0<=0 或能量过低, 持续一段时间

输出: 控制台报告 + JSON。注意自动检测会有误报, 问题窗口须经听感确认后
再写入 songs.json 交给 qc_f0patch.py 处理。

用法:
  runtime/python.exe qc_gate.py <song_key>
song_key 及文件路径见 songs.json。
"""
import os, sys, types, json
import numpy as np, soundfile as sf, librosa

def _find_rvc_root():
    d = os.path.dirname(os.path.abspath(__file__))
    for cand in (d, os.path.dirname(d)):
        if os.path.isdir(os.path.join(cand, 'infer')) or \
           os.path.isfile(os.path.join(cand, 'bridge.py')):
            return cand
    return os.path.dirname(d)

RVC = _find_rvc_root()
BD  = os.path.join(RVC, 'bridge_out')
HERE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(HERE, 'songs.json')

SR = 44100; SR16 = 16000; HOP = 160
CENTS_TH = 100             # 跑调阈值(音分)
SEG_MIN_TUNE = 0.20
PEAK_NARROW = 0.08
SEG_MIN_ELEC = 0.20
SEG_MIN_MUTE = 0.25


def load_songs():
    with open(CFG_PATH, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    songs = {}
    for key, c in raw.items():
        if key.startswith('_'): continue
        cfg = dict(c)
        for k in ('cover', 'orig_voc'):
            v = cfg.get(k, '')
            if v and not os.path.isabs(v): cfg[k] = os.path.join(RVC, v)
        cfg.setdefault('report', os.path.join(HERE, 'qc_report_%s.json' % key))
        v = cfg.get('report', '')
        if v and not os.path.isabs(v): cfg['report'] = os.path.join(RVC, v)
        songs[key] = cfg
    return songs


def rd(p, sr=SR):
    x, s = sf.read(p, dtype='float64', always_2d=True); x = x.mean(1)
    if s != sr: x = librosa.resample(x, orig_sr=s, target_sr=sr)
    return x


def merge(frames, hop_t, min_len, gap=0.2):
    """帧布尔序列 -> 连续区段 [(t0,t1)], 允许 gap 秒断点合并。"""
    segs = []; i = 0; N = len(frames)
    while i < N:
        if not frames[i]: i += 1; continue
        j = i; last = i
        while j < N:
            if frames[j]: last = j; j += 1
            elif (j - last) * hop_t < gap: j += 1
            else: break
        if (last - i) * hop_t >= min_len:
            segs.append((i * hop_t, last * hop_t + hop_t))
        i = j + 1
    return segs


def main():
    songs = load_songs()
    key = sys.argv[1] if len(sys.argv) > 1 else next(iter(songs))
    cfg = songs[key]
    cover = rd(cfg['cover']); orig = rd(cfg['orig_voc'])
    n = min(len(cover), len(orig)); cover, orig = cover[:n], orig[:n]
    dur = n / SR
    print('QC: %s %.1fs' % (key, dur))

    sys.path.insert(0, HERE)
    os.chdir(RVC); sys.path.insert(0, RVC)
    sys.modules.setdefault('webui', types.ModuleType('webui'))
    os.environ.setdefault('rmvpe_root', 'assets/rmvpe')
    from infer.rmvpe import RMVPE
    _m = RMVPE('assets/rmvpe/rmvpe.pt', is_half=False, device='cuda')

    c16 = librosa.resample(cover.astype(np.float32), orig_sr=SR, target_sr=SR16)
    o16 = librosa.resample(orig.astype(np.float32), orig_sr=SR, target_sr=SR16)
    L = min(len(c16), len(o16)); c16, o16 = c16[:L], o16[:L]
    from qc_gpu_guard import safe_infer
    fc = safe_infer(_m, c16, thred=0.03)
    fo = safe_infer(_m, o16, thred=0.03)
    rc = librosa.feature.rms(y=c16, frame_length=1024, hop_length=HOP).squeeze()
    ro = librosa.feature.rms(y=o16, frame_length=1024, hop_length=HOP).squeeze()
    L2 = min(len(fc), len(fo), len(rc), len(ro))
    fc, fo, rc, ro = fc[:L2], fo[:L2], rc[:L2], ro[:L2]
    hop_t = HOP / SR16
    print('帧数 %d (%.1fs)' % (L2, L2*hop_t))

    voiced_c = fc > 0; voiced_o = fo > 0

    # ---- A 跑调 ----
    cents = np.zeros(L2)
    both = voiced_c & voiced_o
    cents[both] = 1200 * np.log2(np.maximum(fo[both], 1) / np.maximum(fc[both], 1))
    tune_frames = both & (np.abs(cents) > CENTS_TH)
    tune_segs = merge(tune_frames, hop_t, SEG_MIN_TUNE)
    filt = []
    for t0, t1 in tune_segs:
        i0, i1 = int(t0/hop_t), min(L2, int(t1/hop_t)+1)
        m = tune_frames[i0:i1]
        if m.any() and abs(np.median(cents[i0:i1][m])) > CENTS_TH:
            filt.append((t0, t1))
    tune_segs = filt

    # ---- B 电音: 翻唱 1-5kHz 平坦度异常规整(金属单频感)且远低于原唱 ----
    NFFT, H2 = 2048, 512
    Sc = np.abs(librosa.stft(cover, n_fft=NFFT, hop_length=H2))**2
    So = np.abs(librosa.stft(orig, n_fft=NFFT, hop_length=H2))**2
    fr = np.fft.rfftfreq(NFFT, 1/SR)
    band = (fr >= 1000) & (fr <= 5000)
    def flatness(Sx):
        Sb = Sx[band]
        return np.exp(np.log(Sb + 1e-10).mean(0)) / (Sb.mean(0) + 1e-10)
    flat_c = flatness(Sc); flat_o = flatness(So)
    hop2_t = H2 / SR
    kf = np.minimum((np.arange(len(flat_c)) * hop2_t / hop_t).astype(int), L2 - 1)
    elec16 = np.zeros(L2, dtype=bool)
    elec16[kf] = (flat_c < 0.012) & (flat_c < 0.25 * flat_o[:len(flat_c)])
    hi_voice = fc > 350
    elec_frames = elec16 & hi_voice & voiced_c
    elec_segs = merge(elec_frames, hop_t, SEG_MIN_ELEC)
    pk_idx = np.argmax(Sc[band], axis=0)
    peak_hz = fr[band][pk_idx]

    # ---- C 闭嘴 ----
    mute_frames = voiced_o & (ro > 0.02) & ((~voiced_c) | (rc < 0.25*ro))
    mute_segs = merge(mute_frames, hop_t, SEG_MIN_MUTE)

    # ---- 报告 ----
    rep = {'song': key, 'duration': dur, 'tune_err': [], 'electronic': [], 'mute': []}
    print('\n== A 跑调区段 %d 个 ==' % len(tune_segs))
    for t0, t1 in tune_segs:
        i0, i1 = int(t0/hop_t), min(L2, int(t1/hop_t)+1)
        m = tune_frames[i0:i1]
        med_c = int(np.median(cents[i0:i1][m])) if m.any() else 0
        cv = fc[i0:i1][voiced_c[i0:i1]]
        ov = fo[i0:i1][voiced_o[i0:i1]]
        print('  %.2f-%.2fs  偏离%+d音分 (翻唱F0≈%.0f 原唱≈%.0f)' % (
            t0, t1, med_c, float(np.median(cv)) if len(cv) else 0.0, float(np.median(ov)) if len(ov) else 0.0))
        rep['tune_err'].append({'t0': round(t0,2), 't1': round(t1,2), 'cents': int(med_c)})
    print('\n== B 电音区段 %d 个 ==' % len(elec_segs))
    for t0, t1 in elec_segs:
        k0 = int(t0/hop2_t); k1 = min(len(flat_c), int(t1/hop2_t)+1)
        mh = np.median(peak_hz[k0:k1])
        print('  %.2f-%.2fs  主峰≈%.0fHz' % (t0, t1, mh))
        rep['electronic'].append({'t0': round(t0,2), 't1': round(t1,2), 'peak_hz': round(float(mh))})
    print('\n== C 闭嘴区段 %d 个 ==' % len(mute_segs))
    for t0, t1 in mute_segs[:30]:
        print('  %.2f-%.2fs' % (t0, t1))
    rep['mute'] = [{'t0': round(t0,2), 't1': round(t1,2)} for t0, t1 in mute_segs]

    with open(cfg['report'], 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print('\nJSON: %s' % cfg['report'])
    print('汇总: 跑调%.1fs 电音%.1fs 闭嘴%.1fs' % (
        sum(b-a for a,b in tune_segs), sum(b-a for a,b in elec_segs), sum(b-a for a,b in mute_segs)))

if __name__ == '__main__':
    main()
