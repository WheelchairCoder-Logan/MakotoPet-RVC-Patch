# -*- coding: utf-8 -*-
"""验证补丁效果: 补丁后分轨在原问题段的音高偏离与频谱平坦度。

用法:
  runtime/python.exe qc_verify.py <song_key>
song_key 及文件路径见 songs.json; 待验证的秒数在 songs.json 的 verify_tune / verify_elec 中。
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
SR = 44100; SR16 = 16000

DEFAULT_TUNE = [(21.3, 21.7), (31.4, 31.7)]
DEFAULT_ELEC = [17.9, 30.4]


def load_songs():
    with open(os.path.join(HERE, 'songs.json'), 'r', encoding='utf-8') as f:
        raw = json.load(f)
    songs = {}
    for key, c in raw.items():
        if key.startswith('_'): continue
        cfg = dict(c)
        for k in ('cover', 'orig_voc', 'patched_vocal'):
            v = cfg.get(k, '')
            if v and not os.path.isabs(v): cfg[k] = os.path.join(RVC, v)
        songs[key] = cfg
    return songs


def rd(p, sr=SR):
    x, s = sf.read(p, dtype='float64', always_2d=True); x = x.mean(1)
    if s != sr: x = librosa.resample(x, orig_sr=s, target_sr=sr)
    return x


def main():
    songs = load_songs()
    key = sys.argv[1] if len(sys.argv) > 1 else next(iter(songs))
    cfg = songs[key]
    old = rd(cfg['cover'])
    new = rd(cfg['patched_vocal'])
    orig = rd(cfg['orig_voc'])
    n = min(len(old), len(new), len(orig))
    old, new, orig = old[:n], new[:n], orig[:n]

    sys.path.insert(0, HERE)
    os.chdir(RVC); sys.path.insert(0, RVC)
    sys.modules.setdefault('webui', types.ModuleType('webui'))
    os.environ.setdefault('rmvpe_root', 'assets/rmvpe')
    from infer.rmvpe import RMVPE
    from qc_gpu_guard import safe_infer
    _m = RMVPE('assets/rmvpe/rmvpe.pt', is_half=False, device='cuda')

    def f0m(x, t0, t1):
        seg = librosa.resample(x[int(t0*SR):int(t1*SR)].astype(np.float32), orig_sr=SR, target_sr=SR16)
        f = safe_infer(_m, seg, thred=0.03, verbose=False)
        v = f[f > 0]
        return float(np.median(v)) if len(v) else 0.0

    print('=== 跑调段修复验证 (补丁前 F0 -> 补丁后 F0 | 原唱 F0) ===')
    for t0, t1 in cfg.get('verify_tune', DEFAULT_TUNE):
        print('  %.1f-%.1fs  旧=%.0f  新=%.0f  原唱=%.0f' % (t0, t1, f0m(old, t0, t1), f0m(new, t0, t1), f0m(orig, t0, t1)))

    print('\n=== 电音段平坦度验证 (1-5kHz 功率谱, 越低越金属) ===')
    def flat(x, t, win=0.4):
        a = int((t-win/2)*SR); b = int((t+win/2)*SR); s = x[a:b]
        S = np.abs(librosa.stft(s, n_fft=2048, hop_length=512))**2
        fq = np.fft.rfftfreq(2048, 1/SR)
        bd = (fq >= 1000) & (fq <= 5000)
        Sb = S[bd]
        fl = np.exp(np.log(Sb+1e-10).mean(0))/(Sb.mean(0)+1e-10)
        return float(np.median(fl))
    for t in cfg.get('verify_elec', DEFAULT_ELEC):
        print('  %.1fs  旧=%.4f  新=%.4f' % (t, flat(old, t), flat(new, t)))

if __name__ == '__main__':
    main()
