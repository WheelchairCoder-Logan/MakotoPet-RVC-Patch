# -*- coding: utf-8 -*-
"""极短高音补洞：RVC 在换气/音符起始处唱错的 0.1-0.2s 短音修补。

场景：源音频（分离人声，=校准参考）本身音高正确，但 RVC 在音符起始瞬间
的极短高音上 ignore 注入的 F0，用回自己的 RMVPE 错读数，唱成 3/4。
这类起始帧无法靠 F0 注入修复（RVC 在起音瞬间用源频谱特征），
用源音频波形按能量匹配替换这几帧，并做短淡入淡出。

只对"源音频正确、RVC 唱错"的极短段生效；参数由调用方给出，
工具本身不硬编码任何歌曲/秒数。

用法:
  runtime/python.exe -I tools/patch_short_notes.py \
      --cover 成品干声.wav --source 源人声.wav \
      --windows 229.00-229.18,230.30-230.52 \
      --out 修补后.wav
"""
import argparse
import numpy as np
import soundfile as sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cover", required=True, help="RVC 成品干声")
    ap.add_argument("--source", required=True, help="源人声（音高正确的分离轨）")
    ap.add_argument("--windows", required=True, help="逗号分隔的 t0-t1 秒窗口")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fade", type=float, default=0.02, help="淡入淡出秒数")
    a = ap.parse_args()

    cv, sr = sf.read(a.cover, dtype="float32", always_2d=True)
    sv, ssr = sf.read(a.source, dtype="float32", always_2d=True)
    if ssr != sr:
        import librosa
        mono = sv.mean(1)
        sv = librosa.resample(mono, orig_sr=ssr, target_sr=sr)[:, None]
    sv = sv.mean(1, keepdims=True)   # 统一单声道
    cv = cv.mean(1, keepdims=True)
    n = min(len(cv), len(sv))
    out = cv[:n, 0].astype(np.float64).copy()   # 一维
    src = sv[:n, 0].astype(np.float64)

    wins = []
    for w in a.windows.split(","):
        w = w.strip()
        if not w:
            continue
        t0, t1 = w.split("-")
        wins.append((float(t0), float(t1)))
    fade = int(a.fade * sr)

    for t0, t1 in wins:
        i0, i1 = int(t0 * sr), min(int(t1 * sr), n)
        seg_c = out[i0:i1]
        seg_s = src[i0:i1]
        # 能量匹配：让源音频段音量贴合成品，避免音量突变
        rc = np.sqrt(np.mean(seg_c ** 2)) + 1e-9
        rs = np.sqrt(np.mean(seg_s ** 2)) + 1e-9
        seg_s = seg_s * (rc / rs)
        # 淡入淡出
        f = min(fade, (i1 - i0) // 3)
        if f > 1:
            env = np.ones(len(seg_s))
            env[:f] = np.linspace(0, 1, f)
            env[-f:] = np.linspace(1, 0, f)
            seg_s = seg_s * env
            seg_c = seg_c * (1 - env)
        out[i0:i1] = seg_c + seg_s
        print("[patch] %.2f-%.2fs 源音频替换 (rms %.3f -> 匹配 %.3f)"
              % (t0, t1, rs, rc), flush=True)

    sf.write(a.out, out.astype(np.float32)[:, None], sr, subtype="FLOAT")
    print("[patch] written %s" % a.out, flush=True)


if __name__ == "__main__":
    main()
