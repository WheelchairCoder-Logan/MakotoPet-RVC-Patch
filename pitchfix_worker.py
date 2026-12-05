# -*- coding: utf-8 -*-
"""pitchfix_worker.py —— 桌宠音高自动校准 worker（独立进程）

由 bridge.py 在 RVC 转换出翻唱人声之后、原唱补洞混音之前调用。
独立进程隔离 RMVPE/ONNX 的显存与全局状态，不污染 bridge 主进程。

链路：
  原唱人声 --GAME x N(合并)--> 音符级 MIDI
  翻唱人声 --RMVPE--> F0 --> 频谱谐波仲裁 --> 局部 PSOLA（其余样本逐位保留）

GAME 的 D3PM 采样带随机性：同一段音频两次可能得到 183 / 186 个音符，
边界也会漂移十几毫秒，偶尔漏掉某个音。这里默认跑 3 遍并按时间轴合并，
把音符固定进缓存——同一首原曲之后走缓存，结果完全可复现。

用法：
  runtime/python.exe -I pitchfix_worker.py --cover=翻唱.wav --orig-vocal=原唱人声.wav \
      --out=校准.wav --report=report.json [--cache-dir=...] [--passes=3] \
      [--lang=ja] [--game-model=...] [--protect="a-b,c-d"] [--json=status.json]

退出码 0 且 out 存在 = 已校准；退出码 0 且 out 不存在 = 无需修改。
"""
import os
import sys
import json
import time
import argparse
import hashlib
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--cover', required=True)
    p.add_argument('--orig-vocal', required=True)
    p.add_argument('--mix', default='',
                   help='原曲（含伴奏）：4:3 窗口的最终目标由它的谐波列重定')
    p.add_argument('--source-vocal', default='',
                   help='RVC 输入源人声；提供时可对音符内亚谐波做 F0 注入重转换')
    p.add_argument('--model', default='mako.pth', help='重转换所用模型')
    p.add_argument('--out', required=True)
    p.add_argument('--report', default='')
    p.add_argument('--json', default='')
    p.add_argument('--cache-dir', default=os.path.join(HERE, 'pitchfix_cache'))
    p.add_argument('--lang', default='ja')
    p.add_argument('--game-model', default='')
    p.add_argument('--protect', default='')
    p.add_argument('--device', default='cuda')
    p.add_argument('--passes', type=int, default=3,
                   help='GAME 提取遍数，默认 3：单遍音符集带随机性'
                        '（226s 两遍读 349Hz、一遍读 464Hz），多遍按时间轴合并才稳定')
    p.add_argument('--threads', type=int, default=0,
                   help='GAME CPU 线程上限，0=自动（核数//3，上限8，负载高时减半）')
    p.add_argument('--min-dur', type=float, default=8.0, help='短于该秒数直接跳过')
    p.add_argument('--pitch-tol', type=float, default=60.0)
    p.add_argument('--orig-guard', action='store_true',
                   help='开启「翻唱已贴合原唱就不改」门控。默认关闭：翻唱与原唱可能'
                        '同时读成 4:3 亚谐波（226s 实测两边都 350Hz），开门控会把'
                        '正确修法挡掉；GAME 幻觉另有 game-below-both 判据兜底')
    p.add_argument('--no-orig-guard', action='store_true',
                   help='（兼容旧参）关闭原唱一致性门控；现已是默认行为')
    p.add_argument('--max-shift', type=float, default=700.0)
    p.add_argument('--min-support', type=float, default=0.55)
    p.add_argument('--support-ratio', type=float, default=0.85)
    p.add_argument('--cover-peak', type=float, default=0.45)
    args, _ = p.parse_known_args()      # 未知参数忽略，避免上游透传导致崩溃
    return args


ARGS = parse_args()                     # 先解析参数，再导入重型依赖


def load_core():
    path = os.path.join(HERE, 'pitchfix', 'pitchfix.py')
    if not os.path.isfile(path):
        raise SystemExit('missing pitchfix/pitchfix.py')
    spec = importlib.util.spec_from_file_location('pitchfix_core', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def file_key(path, extra):
    """内容指纹：时长 + 分帧 RMS 包络（粗量化）。

    不用整文件字节哈希——分离模型在不同显存路径下可能产生浮点末位差异，
    会让同一首歌每次都被判成"新歌"，白白重跑几分钟。包络指纹只反映
    "是不是同一段音频"，对不可闻的数值抖动不敏感。
    """
    import numpy as np
    import soundfile as sf
    info = sf.info(path)
    dur = round(float(info.duration), 1)
    x, sr = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(1)
    n = 64
    seg = np.array_split(x, n) if len(x) >= n else [x]
    env = [float(np.sqrt(np.mean(s.astype(np.float64) ** 2)) if len(s) else 0.0) for s in seg]
    env = np.round(np.array(env) * 20).astype(int)      # 0.05 精度，抗浮点抖动
    h = hashlib.sha1()
    h.update(('%d|%d|' % (dur, int(sr))).encode())
    h.update(env.tobytes())
    h.update(extra.encode('utf-8'))
    return h.hexdigest()[:16]


def merge_passes(passes):
    """多遍音符按时间轴合并：重叠 >60% 视为同一音符，音高取中位。"""
    import numpy as np
    flat = []
    for notes in passes:
        for o in notes:
            flat.append((o['t0'], o['t1'], o['hz']))
    flat.sort(key=lambda r: (r[0], -(r[1] - r[0])))
    merged = []
    for t0, t1, hz in flat:
        dur = max(1e-6, t1 - t0)
        hit = None
        for m in merged:
            ov = min(t1, m['t1']) - max(t0, m['t0'])
            if ov > 0.6 * min(dur, m['t1'] - m['t0']):
                hit = m
                break
        if hit is None:
            merged.append({'t0': t0, 't1': t1, 'hz': hz, 'hs': [hz]})
        else:
            hit['hs'].append(hz)
            if dur > (hit['t1'] - hit['t0']):
                hit['t0'], hit['t1'] = t0, t1
    out = []
    for m in merged:
        hz = float(np.median(m['hs']))
        out.append({'t0': round(m['t0'], 3), 't1': round(m['t1'], 3),
                    'hz': hz, 'midi': float(69 + 12 * np.log2(hz / 440.0))})
    return out


def write_status(ok, **kw):
    if not ARGS.json:
        return
    try:
        rec = {'ok': ok, 't': time.strftime('%H:%M:%S')}
        rec.update(kw)
        with open(ARGS.json, 'w', encoding='utf8') as f:
            json.dump(rec, f, ensure_ascii=False)
    except Exception:
        pass


def lower_priority():
    """把本进程降到低于正常优先级，GAME 的 CPU 推理不抢占前台应用。"""
    if os.name != 'nt':
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k.SetPriorityClass.restype = ctypes.c_int
        k.GetPriorityClass.argtypes = [ctypes.c_void_p]
        k.GetPriorityClass.restype = ctypes.c_uint
        h = k.GetCurrentProcess()
        BELOW_NORMAL = 0x00004000
        if k.SetPriorityClass(h, BELOW_NORMAL):
            print('[pitchfix] priority -> below normal (0x%x)'
                  % k.GetPriorityClass(h), flush=True)
        else:
            print('[pitchfix] priority set failed', flush=True)
    except Exception as e:
        print('[pitchfix] priority set skipped: %s' % e, flush=True)


def main():
    t0 = time.time()
    lower_priority()
    if ARGS.threads and ARGS.threads > 0:
        os.environ['PITCHFIX_THREADS'] = str(ARGS.threads)
    cover, orig, out = ARGS.cover, ARGS.orig_vocal, ARGS.out

    for p, label in ((cover, 'cover'), (orig, 'orig-vocal')):
        if not os.path.isfile(p):
            print('[pitchfix] missing %s: %s' % (label, p), flush=True)
            write_status(False, reason='missing-%s' % label)
            return 1

    import soundfile as sf
    dur = float(sf.info(cover).duration)
    if dur < ARGS.min_dur:
        print('[pitchfix] too short (%.1fs), skip' % dur, flush=True)
        write_status(True, skipped='too-short', dur=round(dur, 1))
        return 0

    core = load_core()

    gm = ARGS.game_model
    if not gm:
        try:
            gm = core.find_game_model(None)
        except SystemExit:
            gm = ''
    key = file_key(orig, '%s|%s|p%d' % (ARGS.lang,
                                        os.path.basename(gm) if gm else 'auto',
                                        ARGS.passes))
    os.makedirs(ARGS.cache_dir, exist_ok=True)
    cache = os.path.join(ARGS.cache_dir, 'notes_%s.json' % key)

    if os.path.isfile(cache):
        print('[pitchfix] notes cache hit: %s' % os.path.basename(cache), flush=True)
        cached = True
        try:
            with open(cache, encoding='utf8') as f:
                notes = json.load(f)
        except Exception:
            notes = None
    else:
        if not gm:
            print('[pitchfix] no GAME model found', flush=True)
            write_status(False, reason='no-game-model')
            return 1
        print('[pitchfix] first run: extracting notes x%d (one-time, 2-8 min)'
              % max(1, ARGS.passes), flush=True)
        try:
            g = core.GameExtractor(gm)
            x = core.rd(orig, g.sr)
            passes = []
            for i in range(max(1, ARGS.passes)):
                passes.append(g.extract(x, lang=ARGS.lang))
                print('[pitchfix] pass %d/%d: %d notes'
                      % (i + 1, max(1, ARGS.passes), len(passes[-1])), flush=True)
            notes = merge_passes(passes)
            with open(cache, 'w', encoding='utf8') as f:
                json.dump(notes, f, ensure_ascii=False)
            print('[pitchfix] merged %d notes -> %s'
                  % (len(notes), os.path.basename(cache)), flush=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            write_status(False, reason='game-failed', err=str(e)[:300])
            return 1
        cached = False

    # 音符内短时亚谐波跌落：PSOLA 修不了 300+ cents，改用 F0 注入重转换。
    # 窗口检测用纯物理判据（翻唱 vs 原唱逐帧比较 + 窄峰比门控），确定性、
    # 不依赖 GAME 随机采样，保证同一首歌每次得到同样的窗口。
    cover_in = cover
    reinjected = []
    evid = []                # 独立证据窗口（物理亚谐波 + 已印证的 4:3）
    reinj_protect = []       # 仅 4:3 窗口需要保护（GAME 目标本身错误）
    if ARGS.source_vocal and os.path.isfile(ARGS.source_vocal):
        rpath = os.path.join(HERE, 'pitchfix', 'reinject.py')
        if os.path.isfile(rpath):
            try:
                spec = importlib.util.spec_from_file_location('pitchfix_reinject', rpath)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                wins = mod.find_windows_physical(cover, orig, HERE)
                # 4:3 亚谐波误读：F0 域判据集体失效时的兜底，用原唱谐波列
                # 定位（短段/弱能量天然排除，三首回归零误伤）。
                # 分工：4:3 窗口只作为"谐波列证据"参与判断，不再进重注入列表。
                # 实测 226s：GAME 音符已给出 464Hz，PSOLA 能把整颗音符补满且位级
                # 保留最好；改用重注入反而在窗口起止留下 ±0.2s 的 350/458 跳变
                # （v16 -477c / v18 +561c）。只有 GAME 给不出目标时才需要注入。
                w43 = []
                try:
                    w43 = mod.find_43_windows(cover, orig, HERE)
                except Exception as _e43:
                    print('[pitchfix] 4:3 detect skipped: %s' % str(_e43)[:160],
                          flush=True)
                if w43:
                    w43 = mod.corroborate_windows(w43, notes, mix_path=ARGS.mix)
                    print('[pitchfix] 4:3 handled by PSOLA: %s'
                          % (', '.join('%.2f-%.2f' % (w[0], w[1]) for w in w43)
                             or 'none'), flush=True)
                allw = [tuple(w) for w in wins] + [tuple(w) for w in w43]
                evid = [(round(float(w[0]), 3), round(float(w[1]), 3)) for w in allw]
                evid += [(round(float(w[0]), 3), round(float(w[1]), 3)) for w in w43]
                if allw:
                    print('[pitchfix] subharmonic windows: %s'
                          % ', '.join('%.2f-%.2f' % (w[0], w[1]) for w in allw),
                          flush=True)
                    tmpcov = os.path.join(os.path.dirname(out),
                                          '_reinjected_' + os.path.basename(cover))
                    mod.reinject(cover, ARGS.source_vocal, orig, tmpcov, allw,
                                 HERE, ARGS.model)
                    if os.path.isfile(tmpcov):
                        cover_in = tmpcov
                        reinjected = [[round(w[0], 3), round(w[1], 3)]
                                      for w in allw]
                        # 已注入的 4:3 窗口必须保护：注入已经把整段 F0 写对，
                        # 再让 PSOLA 搬一次就是二次变调（实测 226-228 出电音）。
                        # 边界再外扩 0.25s：紧邻的音符常被 GAME 切成半个，
                        # 目标音高也带着同一个误读（225.63-226.11 实测被抬 +586c），
                        # 这段保持原样才与参考一致。
                        reinj_protect = [[round(max(0.0, float(w[0]) - 0.25), 3),
                                          round(float(w[1]) + 0.25, 3)]
                                         for w in w43]
            except Exception as e:
                print('[pitchfix] reinject skipped: %s' % str(e)[:200], flush=True)

    report = ARGS.report or os.path.join(os.path.dirname(out), '_pitchfix_report.json')
    extra = ['--device', ARGS.device,
             '--rvc-root', HERE,          # worker 与 RVC 根同级，不依赖 cwd
             '--pitch-tol', str(ARGS.pitch_tol),
             '--max-shift', str(ARGS.max_shift),
             '--min-support', str(ARGS.min_support),
             '--support-ratio', str(ARGS.support_ratio),
             '--cover-peak', str(ARGS.cover_peak),
             '--notes-cache', cache]
    if gm:
        extra += ['--game-model', gm]
    if not ARGS.orig_guard:
        extra += ['--no-orig-guard']
    # 独立证据窗口：物理亚谐波窗口 + 已被 GAME 印证的 4:3 窗口。
    # 大改（>400c）必须有它们覆盖，才能豁免原唱一致性门控（226s 实测）。
    if evid:
        extra += ['--evidence', ','.join('%.2f-%.2f' % (a, b) for a, b in evid)]
    # 4:3 重注入区间必须保护：GAME 在同段的目标音高也是错的亚谐波，
    # 不保护会被 PSOLA 按 GAME 改回错误音高。
    prot = ARGS.protect or ''
    if reinj_protect:
        auto = ','.join('%.2f-%.2f' % (a, b) for a, b in reinj_protect)
        prot = (prot + ',' + auto) if prot else auto
    if prot:
        extra += ['--protect', prot]

    print('[pitchfix] calibrating %.1fs (lang=%s)' % (dur, ARGS.lang), flush=True)
    try:
        info = core.calibrate(cover=cover_in, out=out, orig_vocal=orig, report=report,
                              lang=ARGS.lang, extra=extra) or {}
    except Exception as e:
        import traceback
        traceback.print_exc()
        write_status(False, reason='exception', err=str(e)[:300])
        return 1

    fixes = len(info.get('fixed') or [])
    pct = float(info.get('changed_frames_pct') or 0.0)
    tm = info.get('timing') or {}
    if tm:
        print('[pitchfix] timing: %s'
              % ' '.join('%s=%.1fs' % (k, v) for k, v in tm.items()), flush=True)

    # 没有任何修正时不留输出，让 bridge 继续用原始翻唱轨（避免无谓重采样）。
    # 但 F0 注入重转换本身就是修正，即使 pitchfix 无音符可修也要保留。
    if fixes == 0 and not reinjected and os.path.exists(out):
        try:
            os.remove(out)
        except Exception:
            pass
        print('[pitchfix] no confident wrong note, keep original cover', flush=True)
        write_status(True, fixes=0, sec=round(time.time() - t0, 1), cached=cached)
        return 0

    print('[pitchfix] done: %d notes fixed, %.2f%% frames shifted, %.1fs'
          % (fixes, pct, time.time() - t0), flush=True)
    write_status(True, fixes=fixes, pct=round(pct, 2),
                 sec=round(time.time() - t0, 1), cached=cached,
                 reinjected=reinjected)
    return 0


if __name__ == '__main__':
    sys.exit(main())
