# -*- coding: utf-8 -*-
"""GPU 守护: 长时满推理下防止显存累积与驱动超时。

三个手段:
  1) safe_infer: RMVPE 全曲推理按 20 秒分块, 避免单次超长 STFT / graph
  2) release: 阶段间清 CUDA graph 缓存 + empty_cache + gc, 防显存累积
  3) GPUMonitor: 后台采样显存/温度/利用率到日志, 超阈值写警告

用法:
  from qc_gpu_guard import safe_infer, release, GPUMonitor
"""
import os, time, threading, subprocess
import numpy as np

SR16, HOP = 16000, 160
CHUNK_SEC = 20.0          # 单次 RMVPE 推理上限(秒)
WARN_VRAM_MB = 6500       # 显存警告阈值(8GB 卡留余量)
WARN_TEMP_C = 82          # 温度警告阈值


def release(owner=None):
    """阶段间释放显存: 清 CUDA graph 缓存 + empty_cache + gc。
    owner 为 RMVPE/VC 等持有 _rvc_cuda_graph_cache 的对象。"""
    import gc, torch
    if owner is not None:
        try:
            from tools.cuda_graph import clear_cuda_graph_cache
            clear_cuda_graph_cache(owner)
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _vram_used():
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.used,temperature.gpu,utilization.gpu',
             '--format=csv,noheader,nounits'], timeout=5)
        parts = [x.strip() for x in out.decode('utf-8', 'ignore').split('\n')[0].split(',')]
        return float(parts[0]), float(parts[1]), float(parts[2])
    except Exception:
        return 0.0, 0.0, 0.0


def safe_infer(rmvpe, audio16, thred=0.03, chunk_sec=CHUNK_SEC, verbose=True):
    """分段 RMVPE 推理: 整首 16k 单声道切成 <=20s 块, 逐块推理后拼接 F0。
    边界按 HOP 对齐, 块间 0.6s 重叠取平均, 避免边界跳变。"""
    n = len(audio16)
    step = int(chunk_sec*SR16)
    ov = int(0.6*SR16)
    if n <= step:
        f = np.asarray(rmvpe.infer_from_audio(audio16.astype(np.float32), thred=thred))
        release(rmvpe)
        return f
    out = np.zeros(n // HOP + 1, dtype=np.float32)
    wsum = np.zeros(n // HOP + 1, dtype=np.float32)
    s = 0
    k = 0
    while s < n:
        e = min(n, s + step)
        a = max(0, s - ov if k > 0 else s)
        seg = audio16[a:e].astype(np.float32)
        f = np.asarray(rmvpe.infer_from_audio(seg, thred=thred))
        off = int(round(a / HOP))
        m = min(len(f), len(out) - off)
        if m > 0:
            w = np.ones(m, dtype=np.float32)
            fade = int(0.3/(HOP/SR16))
            fade = min(fade, m//4)
            if k > 0 and fade > 0:
                w[:fade] = np.linspace(0, 1, fade)
            if e < n and fade > 0:
                w[-fade:] = np.linspace(1, 0, fade)
            out[off:off+m] += f[:m]*w
            wsum[off:off+m] += w
        if verbose and (k % 3 == 0):
            v, t, u = _vram_used()
            print('    [GPU 守护] 块%d/%d 显存%.0fMB 温度%.0fC 占用%.0f%%' %
                  (k+1, (n//step)+1, v, t, u), flush=True)
        del seg, f
        release(rmvpe)
        s = e
        k += 1
    out = np.where(wsum > 1e-6, out/np.maximum(wsum, 1e-6), 0.0)
    return out


class GPUMonitor:
    """后台线程: 每 interval 秒采样一次显存/温度, 超阈值写警告日志。"""

    def __init__(self, log_path=None, interval=5.0):
        self.log_path = log_path or (os.path.dirname(__file__) + '/_gpu_monitor.log')
        self.interval = interval
        self._stop = threading.Event()
        self._th = None
        self.peak_vram = 0.0
        self.peak_temp = 0.0
        self.warnings = []

    def start(self):
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()
        return self

    def _run(self):
        with open(self.log_path, 'a', encoding='utf-8') as fp:
            fp.write('\n=== GPU 监控启动 %s ===\n' % time.strftime('%H:%M:%S'))
            while not self._stop.is_set():
                v, t, u = _vram_used()
                self.peak_vram = max(self.peak_vram, v)
                self.peak_temp = max(self.peak_temp, t)
                line = '%s 显存%.0fMB 温度%.0fC 占用%.0f%%' % (time.strftime('%H:%M:%S'), v, t, u)
                fp.write(line + '\n'); fp.flush()
                if v > WARN_VRAM_MB or t > WARN_TEMP_C:
                    w = '⚠ 超阈值: ' + line
                    self.warnings.append(w)
                    fp.write(w + '\n'); fp.flush()
                self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        if self._th:
            self._th.join(timeout=2)
        return dict(peak_vram_mb=self.peak_vram, peak_temp_c=self.peak_temp,
                    warnings=len(self.warnings))
