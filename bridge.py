# -*- coding: utf-8 -*-
# bridge.py —— 分离 + 翻唱（分离走子进程，显存不打架）
# 启动：runtime\python.exe -I bridge.py
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF",
                      "expandable_segments:True,max_split_size_mb:64")
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")

import sys, uuid, json, shutil, subprocess, traceback, logging, time, threading, math
import numpy as np

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

# 以脚本所在目录为 RVC 根，而不是启动时的 cwd：
# 桌宠若用绝对路径从其它工作目录拉起本脚本，getcwd() 会指向别处，
# 导致 assets/、runtime/、logs/ 全部找不到。chdir 保证相对路径一致。
now_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(now_dir)
os.environ.setdefault("weight_root", "assets/weights")
os.environ.setdefault("index_root", "logs")
os.environ.setdefault("outside_index_root", "assets/indices")
os.environ.setdefault("rmvpe_root", "assets/rmvpe")
os.environ.setdefault("weight_pymss_root", "assets/pymss_weights")

RUNTIME_PYTHON = os.path.join(now_dir, "runtime", "python.exe")
if not os.path.exists(RUNTIME_PYTHON):
    for cand in (os.path.join(now_dir, "python_embeded", "python.exe"),
                 os.path.join(now_dir, "py310", "python.exe")):
        if os.path.exists(cand):
            RUNTIME_PYTHON = cand
            break
logging.info("using python: %s", RUNTIME_PYTHON)

sys.path.insert(0, now_dir)

from flask import Flask, request, send_file, jsonify
from configs.config import Config
from infer.vc.modules import VC

_cfg = Config()
vc = VC(_cfg)

app = Flask(__name__)
OUT_DIR = os.path.join(now_dir, "bridge_out")
os.makedirs(OUT_DIR, exist_ok=True)

_infer_lock = threading.Lock()
_loaded_model = [None]

DEFAULT_MODEL = "mako.pth"
SPEAKER_ID    = 0

DEFAULT_F0    = os.environ.get("RVC_F0_METHOD", "rmvpe")
FALLBACK_F0   = os.environ.get("RVC_F0_FALLBACK", "pm")
SILENT_PEAK_THRESHOLD = 500
# 静音段跳过推理，直接输出静音
SILENT_SKIP = os.environ.get("RVC_SILENT_SKIP", "1") in ("1", "true", "True")

# 分段推理长度（秒）；分段用于降低长音频显存峰值，0 表示不分段
SEGMENT_SEC = int(os.environ.get("RVC_SEGMENT_SEC", "15"))
# OOM 降级时的最小分段长度（秒）
MIN_SEGMENT_SEC = int(os.environ.get("RVC_MIN_SEGMENT_SEC", "4"))
# OOM 时最多二分层数
MAX_SPLIT_DEPTH = int(os.environ.get("RVC_MAX_SPLIT_DEPTH", "3"))

OVERLAP_SEC = 3
CROSS_TYPE  = "cosine"
WORK_SR     = 16000

# 是否把各分段单独存盘
DUMP_SEGMENTS = os.environ.get("RVC_DUMP_SEGMENTS", "1") in ("1", "true", "True")

# 人声分离模型
SEP_MODEL_ID = os.environ.get("RVC_SEP_MODEL", "karaoke-mel-roformer-10.1956")
SEP_FORMAT   = "wav"

# ---- QC 自动补丁（窗口级 F0 注入，自动检索，无需 songs.json 手工窗口）----
# RVC 人声轨产出后先跑：自动检测 4:3 误读窗口（pyworld 与 RMVPE 分歧），
# 窗口内用 pyworld 真值重转换；窗口外逐样本不动。跑完再交给 pitchfix 做音符级复核。
QC_AUTO          = os.environ.get("RVC_QC_AUTO", "1") in ("1", "true", "True")
QC_AUTO_TIMEOUT  = int(os.environ.get("RVC_QC_AUTO_TIMEOUT", "1200"))

# ---- 音高自动校准（pitchfix）----
# RVC 人声轨产出后，用音符级判据（GAME MIDI + 原唱频谱谐波仲裁）挑出确定唱错的音，
# 只在这些位置做局部 PSOLA 重合成，其余样本逐位保留；之后才做原唱兜底混音。
PITCHFIX         = os.environ.get("RVC_PITCHFIX", "1") in ("1", "true", "True")
PITCHFIX_LANG    = os.environ.get("RVC_PITCHFIX_LANG", "ja")
PITCHFIX_GAME    = os.environ.get("RVC_PITCHFIX_GAME_MODEL", "")
PITCHFIX_PROTECT = os.environ.get("RVC_PITCHFIX_PROTECT", "")
PITCHFIX_PASSES  = os.environ.get("RVC_PITCHFIX_PASSES", "3")
PITCHFIX_THREADS = os.environ.get("RVC_PITCHFIX_THREADS", "0")
PITCHFIX_TIMEOUT = int(os.environ.get("RVC_PITCHFIX_TIMEOUT", "2400"))
PITCHFIX_CACHE   = os.environ.get("RVC_PITCHFIX_CACHE", os.path.join(now_dir, "pitchfix_cache"))

# ---- 金标准闸门链路（v9 对齐）----
# 【实验链路】默认关闭。该链路会改动全曲大量窗口，仅保留代码备用。
# 开启后：pitchfix 仍跑但只用于生成 GAME 音符缓存，音频输出丢弃；
# 随后 goldflow 用「全曲检验过的 F0 参考池」做注入（双验收），
# 仅注入仍失败的音符才原曲替换；改动量与替换量超上限即拒绝交付。
GOLDFLOW          = os.environ.get("RVC_GOLDFLOW", "0") in ("1", "true", "True")
GOLDFLOW_MAX_CHANGE  = os.environ.get("RVC_GOLDFLOW_MAX_CHANGE", "15.0")
GOLDFLOW_MAX_REPLACE = os.environ.get("RVC_GOLDFLOW_MAX_REPLACE", "5.0")
GOLDFLOW_TIMEOUT  = int(os.environ.get("RVC_GOLDFLOW_TIMEOUT", "3600"))

# ---- 原唱补洞 ----
# 翻唱 F0=0 且能量相对原唱塌陷时，在成品域用未分离原曲替换该段并等功率淡化。
# karaoke 人声+伴奏用于翻唱与混音；bs 人声仅作判据参照与混音系数拟合。
ORIG_PATCH        = os.environ.get("RVC_ORIG_PATCH", "1") in ("1", "true", "True")
ORIG_PATCH_MODEL  = os.environ.get("RVC_ORIG_PATCH_MODEL", "vocals-bs-roformer-368")
ORIG_PATCH_RATIO  = float(os.environ.get("RVC_ORIG_PATCH_RATIO", "0.45"))

INDEX_RATE_MAX = float(os.environ.get("RVC_INDEX_RATE_MAX", "0.75"))
# 强制不使用 index
DISABLE_INDEX = os.environ.get("RVC_DISABLE_INDEX", "0") in ("1", "true", "True")

# ---- 大跨度变调时自动降低 index_rate ----
AUTO_INDEX_RATE   = os.environ.get("RVC_AUTO_INDEX_RATE", "1") in ("1", "true", "True")
INDEX_DROP_MIN_KEY = int(os.environ.get("RVC_INDEX_DROP_MIN_KEY", "6"))    # |pitch| >= 此值才降
INDEX_DROP_TO      = float(os.environ.get("RVC_INDEX_DROP_TO", "0.30"))    # 降到多少

# ---- f0 八度守卫：在 vc.get_f0 返回后修正 f0 ----
# 只升不降：rmvpe 的八度错误绝大多数是"测低了"，仅上推八度，
# 只有不可能是人声基频的极端值才允许下降。
# 直通开关：1 = 不做任何 f0 后处理，等同原生 RVC
F0_PASSTHROUGH  = os.environ.get("RVC_F0_PASSTHROUGH", "0") in ("1", "true", "True")
F0_GUARD        = os.environ.get("RVC_F0_GUARD", "1") in ("1", "true", "True")
F0_GUARD_RADIUS = int(os.environ.get("RVC_F0_GUARD_RADIUS", "5"))     # 保边中值半径(帧)
F0_GUARD_TH     = float(os.environ.get("RVC_F0_GUARD_TH", "2.0"))     # 保边阈值(半音,颤音不受影响)
F0_GUARD_LOW    = float(os.environ.get("RVC_F0_GUARD_LOW", "0.75"))   # 整轨过低判定系数(相对 lo)
F0_GUARD_HIGH   = float(os.environ.get("RVC_F0_GUARD_HIGH", "1.35"))  # 兼容保留
F0_UP_TH     = float(os.environ.get("RVC_UP_TH", "11.0"))     # 低于锚定多少半音才判"掉八度"
# 只上推落在模型音域下方的帧，音域内不动
F0_UP_INRANGE = os.environ.get("RVC_UP_INRANGE", "0") in ("1", "true", "True")
F0_CEIL_MUL  = float(os.environ.get("RVC_CEIL_MUL", "2.6"))   # 硬天花板 = hi * 该系数
F0_ABS_CEIL  = float(os.environ.get("RVC_ABS_CEIL", "700"))   # 硬天花板绝对值(Hz)
F0_MAX_STEP  = float(os.environ.get("RVC_MAX_STEP", "1.5"))   # 斜率限制(半音/帧)
# 迭代上推 + 落点软压缩
F0_ITER_UP   = os.environ.get("RVC_ITER_UP", "1") in ("1", "true", "True")
F0_CEIL_RATIO = float(os.environ.get("RVC_CEIL_RATIO", "0.5"))  # 超出音域部分保留比例
F0_CEIL_KNEE  = float(os.environ.get("RVC_CEIL_KNEE", "6.0"))   # 软拐点(半音),以内不压
# 八度归一 + 局部八度连续性修正
F0_OCT_NORM   = os.environ.get("RVC_OCT_NORM", "1") in ("1", "true", "True")
F0_OCT_HI     = float(os.environ.get("RVC_OCT_HI", "1.9"))     # 上界 = main × 该值
F0_OCT_LO     = float(os.environ.get("RVC_OCT_LO", "0.55"))    # 下界 = main × 该值
# 局部连续性：与局部中位数差 [lo,hi] 半音 = 一个八度错误
F0_CONT       = os.environ.get("RVC_OCT_CONT", "1") in ("1", "true", "True")
F0_CONT_LO    = float(os.environ.get("RVC_OCT_CONT_LO", "9.0"))
F0_CONT_HI    = float(os.environ.get("RVC_OCT_CONT_HI", "15.0"))
F0_CONT_R     = int(os.environ.get("RVC_OCT_CONT_R", "15"))    # 中位数半窗(帧)
# 成段保护：连续异常段视为真实旋律，不修正
F0_MIN_RUN    = int(os.environ.get("RVC_OCT_MIN_RUN", "12"))   # 连续多少帧以上算"成段"
F0_NORM_MAX_SHARE = float(os.environ.get("RVC_OCT_MAX_SHARE", "0.15"))
# 向下修正默认关闭；真实高音与"测高了"在 f0 曲线上无法区分，漏修代价更小
F0_CONT_DOWN = os.environ.get("RVC_OCT_CONT_DOWN", "0") in ("1", "true", "True")
F0_CONT_DOWN_MAXRUN = int(os.environ.get("RVC_OCT_CONT_DOWN_MAXRUN", "5"))
F0_CONT_ISO  = float(os.environ.get("RVC_OCT_CONT_ISO", "0.6"))  # 孤立判定系数
# 音域锚定：以模型音域为锚点，整段平移偏离一个八度的落点
F0_RANGE_ANCHOR = os.environ.get("RVC_F0_RANGE_ANCHOR", "1") in ("1", "true", "True")
F0_RANGE_MID_MUL = float(os.environ.get("RVC_F0_RANGE_MID_MUL", "1.50"))  # 主音区落点 > hi×此值
F0_RANGE_LO_MUL  = float(os.environ.get("RVC_F0_RANGE_LO_MUL", "0.75"))   # 主音区落点 < lo×此值
F0_RANGE_OK_MUL  = float(os.environ.get("RVC_F0_RANGE_OK_MUL", "1.10"))   # 平移后须 ≤ hi×此值
# 落点软限幅：超出音域上沿 s 半音 -> KNEE + CAP*tanh((s-KNEE)/CAP)
F0_CEIL_CAP   = float(os.environ.get("RVC_CEIL_CAP", "8.0"))
F0_SUBHARM    = os.environ.get("RVC_SUBHARM", "0") in ("1", "true", "True")
F0_SUBHARM_MIN = float(os.environ.get("RVC_SUBHARM_MIN", "70"))   # 真基频下限(Hz)
F0_SEG_LOG      = os.environ.get("RVC_F0_SEG_LOG", "1") in ("1", "true", "True")
F0_DUMP         = os.environ.get("RVC_F0_DUMP", "0") in ("1", "true", "True")  # 导出 f0 曲线到 f0_dump.csv
F0_DUMP_SEG     = [0]
F0_SUBHARM_MARGIN = float(os.environ.get("RVC_SUBHARM_MARGIN", "1.05"))  # 谐波列需更完整
F0_SUBHARM_AMP = float(os.environ.get("RVC_SUBHARM_AMP", "0.25"))  # 次谐波基波强度下限
MODEL_SR_FALLBACK = int(os.environ.get("RVC_MODEL_SR", "44100"))   # 拿不到 tgt_sr 时用
_F0_LAST = {"global": 0, "up": 0, "down": 0, "anchor": 0.0, "iter": 0, "ceil": 0,
            "sub": 0}
# 整首歌的八度平移量（单位：八度，负=降），run_task 算一次后各段共用
F0_SONG_SHIFT = [0]
# 最近一次全曲音高分位 (p10, p50, p90)，用于日志
_F0_SPAN_LAST = [None]


def plan_octave_shift(src_f0, pitch, lo, hi):
    """整首歌落点是否整体偏离模型音域恰好一个八度 -> 返回平移量(八度)与新落点。"""
    try:
        if not src_f0 or src_f0 <= 0 or not (hi > lo > 0):
            return 0, (src_f0 * (2.0 ** (pitch / 12.0))) if src_f0 else 0.0
        land = float(src_f0) * (2.0 ** (float(pitch) / 12.0))
        sh = 0
        while (land > hi * F0_RANGE_MID_MUL and sh > -2
               and lo * 0.95 <= land / 2.0 <= hi * F0_RANGE_OK_MUL):
            land /= 2.0
            sh -= 1
        while (land < lo * F0_RANGE_LO_MUL and sh < 2
               and lo * 0.95 <= land * 2.0 <= hi * F0_RANGE_OK_MUL):
            land *= 2.0
            sh += 1
        return sh, land
    except Exception:
        return 0, 0.0

# ==================== 自动清理 bridge_out ====================
# 长期运行会堆积大量中间产物：<job>_in / _vocal / _ins 目录、_seg.wav、
# _whole.wav、_sep.json、dbg_seg_*.wav，以及每次上传的 <task_id>.wav。
# 以下按"存活时间 + 磁盘占用上限"两条规则定期清理。
CLEANUP_ENABLED = os.environ.get("RVC_CLEANUP", "1") in ("1", "true", "True")
# 扫描间隔（秒）
CLEANUP_INTERVAL_SEC = int(os.environ.get("RVC_CLEANUP_INTERVAL", "600"))
# 成品（翻唱人声 / 伴奏 / final）保留时长（秒），默认 6 小时
CLEANUP_MAX_AGE_SEC = int(os.environ.get("RVC_CLEANUP_MAX_AGE", str(6 * 3600)))
# 调试分段 dbg_seg_*.wav 保留时长（秒），默认 30 分钟
CLEANUP_DBG_AGE_SEC = int(os.environ.get("RVC_CLEANUP_DBG_AGE", str(30 * 60)))
# 中间临时文件（_seg/_whole/_sep.json/上传原件）保留时长（秒），默认 30 分钟
CLEANUP_TMP_AGE_SEC = int(os.environ.get("RVC_CLEANUP_TMP_AGE", str(30 * 60)))
# bridge_out 总占用超过此值(MB)时，强制从最旧文件开始删，直到降到阈值以下
CLEANUP_MAX_TOTAL_MB = int(os.environ.get("RVC_CLEANUP_MAX_MB", "2048"))
# 可选：额外清理的日志目录（比如你把 stdout 重定向到了 logs\bridge.log）
CLEANUP_LOG_DIR = os.environ.get("RVC_CLEANUP_LOG_DIR", "")
CLEANUP_LOG_AGE_SEC = int(os.environ.get("RVC_CLEANUP_LOG_AGE", str(24 * 3600)))
CLEANUP_LOG_MAX_MB = int(os.environ.get("RVC_CLEANUP_LOG_MAX_MB", "256"))
# 任务完成后，其成品仍保护的时长（秒），给桌宠留出下载窗口，默认 1 小时
CLEANUP_KEEP_AFTER_DONE_SEC = int(os.environ.get("RVC_CLEANUP_KEEP_DONE", str(3600)))
# _tasks 内存表条目存活时长（秒），超时后从内存移除（不影响已落盘文件），默认 6 小时
TASK_TABLE_TTL_SEC = int(os.environ.get("RVC_TASK_TABLE_TTL", str(6 * 3600)))
# 启动时是否立即清理一次历史残留
CLEANUP_ON_START = os.environ.get("RVC_CLEANUP_ON_START", "1") in ("1", "true", "True")

_tasks = {}
_tasks_lock = threading.Lock()
# 正在运行的任务的 task_id，其相关文件在清理时被跳过
_active_ids = set()
_active_lock = threading.Lock()


def _protected_names():
    """清理时必须跳过的成品文件名：运行中任务，以及完成后下载窗口内的任务。"""
    names = set()
    now = time.time()
    with _tasks_lock:
        for t in _tasks.values():
            running = (t.get("status") == "running")
            if not running:
                fin = t.get("finished_at")
                if fin is None or (now - fin) > CLEANUP_KEEP_AFTER_DONE_SEC:
                    continue
            for k in ("result", "vocal", "instrumental"):
                v = t.get(k)
                if v:
                    names.add(os.path.basename(str(v)))
    return names


def gc_task_table():
    """回收内存里的过期任务条目，避免 _tasks 无限增长。"""
    now = time.time()
    with _tasks_lock:
        dead = [tid for tid, t in _tasks.items()
                if (now - t.get("created_at", now)) > TASK_TABLE_TTL_SEC]
        for tid in dead:
            _tasks.pop(tid, None)
        return len(dead)


def _active_prefixes():
    """正在运行的任务 id 前缀，其文件一律跳过"""
    with _active_lock:
        return tuple(_active_ids)


def _is_protected(name):
    if name in _protected_names():
        return True
    for p in _active_prefixes():
        if p and name.startswith(p):
            return True
    return False


def _dir_size_bytes(path):
    total = 0
    try:
        for root, _dirs, files in os.walk(path):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                except Exception:
                    pass
    except Exception:
        pass
    return total


def _rm(path, is_dir=False):
    try:
        if is_dir:
            shutil.rmtree(path, ignore_errors=True)
        else:
            os.remove(path)
        return True
    except Exception:
        return False


def cleanup_out_dir(force=False):
    """清理 bridge_out 下的过期产物。"""
    if not os.path.isdir(OUT_DIR):
        return {"freed": 0, "removed": 0}

    now = time.time()
    freed = 0
    removed = 0

    def _age(p):
        try:
            return now - os.path.getmtime(p)
        except Exception:
            return 0.0

    def _size(p, is_dir=False):
        try:
            return _dir_size_bytes(p) if is_dir else os.path.getsize(p)
        except Exception:
            return 0

    entries = []
    try:
        entries = os.listdir(OUT_DIR)
    except Exception:
        return {"freed": 0, "removed": 0}

    for name in entries:
        path = os.path.join(OUT_DIR, name)
        is_dir = os.path.isdir(path)
        age = _age(path)

        if not force and _is_protected(name):
            continue

        # 1) 调试分段：最快过期
        if not is_dir and name.startswith("dbg_seg_") and name.endswith(".wav"):
            if age > CLEANUP_DBG_AGE_SEC:
                s = _size(path)
                if _rm(path):
                    freed += s; removed += 1
            continue

        # 2) 中间临时文件
        if not is_dir and (name.endswith("_seg.wav") or name.endswith("_whole.wav")
                           or name.endswith("_sep.json")):
            if age > CLEANUP_TMP_AGE_SEC:
                s = _size(path)
                if _rm(path):
                    freed += s; removed += 1
            continue

        # 3) job 中间目录
        if is_dir:
            if age > CLEANUP_MAX_AGE_SEC:
                s = _size(path, True)
                if _rm(path, True):
                    freed += s; removed += 1
            continue

        # 4) 其他文件（成品 / 上传原件）
        if age > CLEANUP_MAX_AGE_SEC:
            s = _size(path)
            if _rm(path):
                freed += s; removed += 1

    # 5) 总占用超限 -> 按最旧优先继续删
    try:
        limit = CLEANUP_MAX_TOTAL_MB * 1024 * 1024
        if limit > 0:
            total = _dir_size_bytes(OUT_DIR)
            if total > limit:
                cand = []
                for name in os.listdir(OUT_DIR):
                    p = os.path.join(OUT_DIR, name)
                    if not force and _is_protected(name):
                        continue
                    try:
                        cand.append((os.path.getmtime(p), p, os.path.isdir(p)))
                    except Exception:
                        pass
                cand.sort()  # 最旧的排前面
                for _mt, p, isd in cand:
                    if total <= limit:
                        break
                    s = _size(p, isd)
                    if _rm(p, isd):
                        total -= s; freed += s; removed += 1
    except Exception:
        pass

    # 可选：清理外部日志目录
    if CLEANUP_LOG_DIR and os.path.isdir(CLEANUP_LOG_DIR):
        try:
            for name in os.listdir(CLEANUP_LOG_DIR):
                p = os.path.join(CLEANUP_LOG_DIR, name)
                if not os.path.isfile(p):
                    continue
                if not (name.endswith(".log") or name.endswith(".txt")):
                    continue
                if _age(p) > CLEANUP_LOG_AGE_SEC:
                    s = _size(p)
                    if _rm(p):
                        freed += s; removed += 1
            # 日志目录整体超限也清
            llimit = CLEANUP_LOG_MAX_MB * 1024 * 1024
            if llimit > 0:
                ltot = _dir_size_bytes(CLEANUP_LOG_DIR)
                if ltot > llimit:
                    cand = []
                    for name in os.listdir(CLEANUP_LOG_DIR):
                        p = os.path.join(CLEANUP_LOG_DIR, name)
                        if os.path.isfile(p):
                            cand.append((_age(p) * -1, p))  # 越旧 age 越大，-age 越小 -> 排前
                    cand.sort()
                    for _k, p in cand:
                        if ltot <= llimit:
                            break
                        s = _size(p)
                        if _rm(p):
                            ltot -= s; freed += s; removed += 1
        except Exception:
            pass

    if removed:
        logging.info("cleanup: removed %d items, freed %.1f MB, dir=%.1f MB",
                     removed, freed / 1048576.0,
                     _dir_size_bytes(OUT_DIR) / 1048576.0)
    else:
        logging.info("cleanup: nothing to remove, dir=%.1f MB",
                     _dir_size_bytes(OUT_DIR) / 1048576.0)
    return {"freed": freed, "removed": removed}


def _cleanup_worker():
    """后台定期清理线程"""
    while True:
        try:
            time.sleep(CLEANUP_INTERVAL_SEC)
            if not CLEANUP_ENABLED:
                continue
            cleanup_out_dir()
            n = gc_task_table()
            if n:
                logging.info("cleanup: dropped %d stale task records", n)
        except Exception:
            try:
                logging.exception("cleanup worker error")
            except Exception:
                pass


def start_cleanup_thread():
    """启动后台清理线程。"""
    if not CLEANUP_ENABLED:
        logging.info("cleanup: disabled (RVC_CLEANUP=0)")
        return None
    t = threading.Thread(target=_cleanup_worker, daemon=True, name="bridge-cleanup")
    t.start()
    logging.info("cleanup: worker started, interval=%ds, keep_done=%ds, "
                 "max_age=%ds, dbg_age=%ds, tmp_age=%ds, max_total=%dMB",
                 CLEANUP_INTERVAL_SEC, CLEANUP_KEEP_AFTER_DONE_SEC,
                 CLEANUP_MAX_AGE_SEC, CLEANUP_DBG_AGE_SEC,
                 CLEANUP_TMP_AGE_SEC, CLEANUP_MAX_TOTAL_MB)
    return t


def find_index(model_name):
    if DISABLE_INDEX:
        logging.info("DISABLE_INDEX=1 -> ignore any .index file")
        return None
    stem = model_name.replace(".pth", "")
    for r in (os.environ["index_root"], os.environ["outside_index_root"]):
        cand = os.path.join(r, stem + ".index")
        if os.path.exists(cand):
            return cand
    return None


# ======================================================================
#  f0 八度守卫
# ======================================================================
# 修正 rmvpe 提取的八度错误（本版本 vc.get_f0 无中值滤波，错误帧直接进模型）。

def _running_median(a, k):
    """滑动窗口中位数（纯 numpy，不依赖 scipy）"""
    a = np.asarray(a, dtype=np.float64)
    n = len(a)
    if n == 0:
        return a
    k = int(k)
    if k <= 1:
        return a.copy()
    if k % 2 == 0:
        k += 1
    if k > n:
        k = n if n % 2 == 1 else n - 1
        if k <= 1:
            return a.copy()
    pad = k // 2
    ap = np.pad(a, (pad, pad), mode="edge")
    w = np.lib.stride_tricks.sliding_window_view(ap, k)
    return np.median(w, axis=1)[:n]


def _despeckle(g, radius, th_semitone):
    """保边中值滤波：只有偏离局部中位数超过阈值的帧才替换。
    颤音（幅度 < 阈值）原样保留，八度跳变（12 半音）被拉回。"""
    med = _running_median(g, 2 * int(radius) + 1)
    d = np.abs(np.log2(np.maximum(g, 1e-6) / np.maximum(med, 1e-6))) * 12.0
    return np.where(d > th_semitone, med, g)


def _voiced_runs(mask):
    """把 bool 数组切成连续 True 段，返回 [(start, end), ...]"""
    runs = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def _protect_sustained(mask, voiced, min_run, max_share):
    """成段保护：剔除成段的异常帧，只保留零散毛刺。
    按连续长度和总占比区分真实旋律与八度错误，返回仍允许修正的 mask。
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return m
    nv = int(np.count_nonzero(voiced)) or 1
    try:
        if float(np.count_nonzero(m)) / float(nv) > float(max_share):
            return np.zeros_like(m)
    except Exception:
        pass
    min_run = int(min_run or 0)
    if min_run <= 0:
        return m
    out = np.zeros_like(m)
    n = len(m)
    i = 0
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]:
                j += 1
            if (j - i) < min_run:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def _main_anchor(semi):
    """全局主音区：直方图峰值（半音域）。比中位数抗离群段。"""
    if len(semi) < 8:
        return float(np.median(semi)) if len(semi) else 0.0
    h, e = np.histogram(semi, bins=120)
    return float(e[int(np.argmax(h))] + (e[1] - e[0]) * 0.5)


def _rate_limit(g, max_step):
    """限制每帧音高变化速率（半音/帧），把残余突变摊成平滑爬升。"""
    if max_step <= 0:
        return g
    y = g.copy()
    last = None
    for t in range(len(y)):
        if last is None:
            last = y[t]
            continue
        d = y[t] - last
        if abs(d) > max_step:
            y[t] = last + (max_step if d > 0 else -max_step)
        last = y[t]
    return y


def fix_octave(f0, lo, hi, low_mul=F0_GUARD_LOW, high_mul=F0_GUARD_HIGH,
               radius=F0_GUARD_RADIUS, th_semitone=F0_GUARD_TH, up_key=None):
    """修正 f0 的八度错误（只升不降）。
      f0    : 已移调的连续基频（pipeline.get_f0 返回的 f0bak）
      lo/hi : 模型音域（Hz）
    返回同形状修正后的 f0；清音帧(f0==0)不参与。
    含整轨过低兜底、逐帧上推、硬天花板、保边中值与斜率限制。
    """
    f = np.asarray(f0, dtype=np.float64).copy().reshape(-1)
    f[~np.isfinite(f)] = 0.0          # NaN/inf 一律当清音，避免污染对数运算
    f[(f > 0) & (f < 20.0)] = 0.0     # 低于 20Hz 不是人声，同样当清音
    voiced = f > 0
    _F0_LAST.update({"global": 0, "up": 0, "down": 0, "anchor": 0.0,
                    "iter": 0, "ceil": 0})
    if int(voiced.sum()) < 8:
        return f

    ceil_hz = max(float(F0_ABS_CEIL), float(hi) * float(F0_CEIL_MUL))

    # 生理范围兜底：只在明显不可能属于人声时才介入
    for _ in range(3):
        m = voiced & (f < 40.0)
        if not m.any():
            break
        f[m] = f[m] * 2.0
    for _ in range(3):
        m = f > ceil_hz * 2.0
        if not m.any():
            break
        f[m] = f[m] / 2.0

    def _anchor_of(arr):
        return float(_main_anchor(np.log2(np.maximum(arr[voiced], 1e-6)) * 12.0))

    anchor_s = _anchor_of(f)
    anchor = float(np.exp2(anchor_s / 12.0))

    # 1) 整轨过低兜底：锚定明显低于模型音域下沿 -> 整首都被测低了一个八度
    n_global = 0
    if lo > 0 and anchor < lo * low_mul:
        m = voiced & (f * 2.0 <= ceil_hz)
        n_global = int(m.sum())
        if n_global:
            f[m] = f[m] * 2.0
            anchor_s = _anchor_of(f)
            anchor = float(np.exp2(anchor_s / 12.0))

    # 2) 逐帧上推：只升不降
    s = np.where(voiced, np.log2(np.maximum(f, 1e-6)) * 12.0, 0.0)
    up_s = np.where(voiced, s + 12.0, 0.0)
    m = (voiced
         & (s < anchor_s - float(F0_UP_TH))
         & (f * 2.0 <= ceil_hz)
         & (np.abs(up_s - anchor_s) < np.abs(s - anchor_s)))
    # 音域内的帧不动，只上推音域下方的帧
    if not F0_UP_INRANGE and lo > 0:
        m = m & (f < float(lo) * 0.95)
    n_up = int(m.sum())
    f[m] = f[m] * 2.0

    # 2b) 下沿迭代：连续上推直到进入模型音域
    n_iter = 0
    if F0_ITER_UP and lo > 0 and anchor >= float(lo):
        floor_hz = float(lo) * 0.95
        for _ in range(3):
            m2 = voiced & (f > 0) & (f < floor_hz) & (f * 2.0 <= ceil_hz)
            if not m2.any():
                break
            f[m2] = f[m2] * 2.0
            n_iter += int(m2.sum())

    # 3) 硬天花板：只有不可能是人声基频的极端值才下降（女声副歌不会触发）
    m_hi = voiced & (f > ceil_hz)
    n_dn = int(m_hi.sum())
    if n_dn:
        f[m_hi] = f[m_hi] / 2.0

    # 3b) 落点软压缩：超出音域上沿的部分按比例压回，保留相对起伏
    n_ceil = 0
    # 女声(pitch=0)不压缩，仅男声升调时启用
    if hi > 0 and float(F0_CEIL_CAP) > 0 and (up_key or 0) > 0:
        # 用 tanh 软限幅：超得越多压得越狠，保持旋律方向
        s_hi = np.where(voiced, np.log2(np.maximum(f, 1e-6) / float(hi)) * 12.0, 0.0)
        over = voiced & (s_hi > float(F0_CEIL_KNEE))
        n_ceil = int(over.sum())
        if n_ceil:
            _cap = float(F0_CEIL_CAP)
            _ex = np.maximum(s_hi - float(F0_CEIL_KNEE), 0.0)
            s2 = float(F0_CEIL_KNEE) + _cap * np.tanh(_ex / _cap)
            f = np.where(over, float(hi) * np.exp2(s2 / 12.0), f)

    # 4) 逐【连续浊音段】平滑：跨清音间隙不能连在一起
    for (a, b) in _voiced_runs(voiced):
        if b - a < 3:
            continue
        g = f[a:b].copy()
        if radius and radius > 0 and len(g) > 8:
            g = _despeckle(g, radius, th_semitone)
        g = np.exp2(_rate_limit(np.log2(np.maximum(g, 1e-6)) * 12.0, F0_MAX_STEP) / 12.0)
        f[a:b] = g

    _F0_LAST.update({"global": n_global, "up": n_up, "down": n_dn,
                    "anchor": anchor, "iter": n_iter, "ceil": n_ceil})
    return f


_F0_GUARD_INSTALLED = [False]


def _spectrum_of(x, sr):
    """整段音频的平均幅度谱（归一化），用于谐波列验证。"""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size < 512:
        return None, None
    N = 8192
    hop = 4096
    win = np.hanning(N)
    acc = None
    n = 0
    for s in range(0, x.size - N, hop):
        seg = x[s:s + N]
        if np.sqrt((seg ** 2).mean()) < 1e-4:
            continue
        W = np.abs(np.fft.rfft(seg * win))
        acc = W if acc is None else acc + W
        n += 1
    if acc is None or n == 0:
        return None, None
    return acc / (n * acc.max()), np.fft.rfftfreq(N, 1.0 / float(sr))


def _amp_at(W, fr, f, sr):
    if W is None or f <= 0 or f >= sr / 2.0 - 50:
        return 0.0
    i = int(np.argmin(np.abs(fr - f)))
    return float(W[max(0, i - 2):i + 3].max())


def _series_score(W, fr, f0, sr, K=6):
    """f0 的谐波列完整度：2..K 次谐波相对基波的平均强度。"""
    a0 = _amp_at(W, fr, f0, sr)
    if a0 <= 1e-9:
        return 0.0
    s = 0.0
    cnt = 0
    for k in range(2, K + 1):
        f = f0 * k
        if f >= sr / 2.0 - 100:
            break
        s += _amp_at(W, fr, f, sr) / a0
        cnt += 1
    return s / max(cnt, 1)


def octave_normalize(f, main, lo_mul=F0_OCT_LO, hi_mul=F0_OCT_HI, max_iter=6):
    """八度归一：把每帧移到 [main*lo_mul, main*hi_mul] 内最近的八度位置。
    仅在升调场景启用；相对音高与邻帧连续性保持不变。
    """
    o = np.asarray(f, dtype=np.float64).copy().reshape(-1)
    o[~np.isfinite(o)] = 0.0
    o[o <= 0.0] = 0.0          # 负数/0 不是合法 f0，一律当清音
    v = o > 0
    n = 0
    if not v.any() or not main or main <= 0:
        return o, 0
    for _ in range(int(max_iter)):
        m = v & (o > main * float(hi_mul))
        if not m.any():
            break
        # 成段的高音视为真实旋律，不砍
        m2 = _protect_sustained(m, v, F0_MIN_RUN, F0_NORM_MAX_SHARE)
        if not m2.any():
            _F0_LAST["norm_prot"] = _F0_LAST.get("norm_prot", 0) + int(m.sum())
            break
        o[m2] = o[m2] / 2.0
        n += int(m2.sum())
    for _ in range(int(max_iter)):
        m = v & (o > 0) & (o < main * float(lo_mul))
        if not m.any():
            break
        # 成段的低音视为真实旋律，不抬
        m2 = _protect_sustained(m, v, F0_MIN_RUN, F0_NORM_MAX_SHARE)
        if not m2.any():
            _F0_LAST["norm_prot"] = _F0_LAST.get("norm_prot", 0) + int(m.sum())
            break
        o[m2] = o[m2] * 2.0
        n += int(m2.sum())
    return o, n


def octave_continuity(f, lo_th=F0_CONT_LO, hi_th=F0_CONT_HI, radius=F0_CONT_R):
    """局部八度连续性修正：与局部中位数相差约一个八度的帧按八度拉回。
    [lo,hi] 半音区间对应一个八度错误；小于 lo 交给平滑，大于 hi 不动。
    默认只做上修，下修可能误伤短促的真实高音。
    """
    o = np.asarray(f, dtype=np.float64).copy().reshape(-1)
    o[~np.isfinite(o)] = 0.0
    o[o <= 0.0] = 0.0
    v = o > 0
    if int(v.sum()) < 8:
        return o, 0
    n = 0
    w = 2 * int(radius) + 1
    for (a, b) in _voiced_runs(v):
        if b - a < 5:
            continue
        s = np.log2(np.maximum(o[a:b], 1e-6)) * 12.0
        med = _running_median(s, w)
        d = s - med
        up = (d > float(lo_th)) & (d < float(hi_th))
        dn = (d < -float(lo_th)) & (d > -float(hi_th))
        # 成段的高音视为真实旋律，不砍
        _ones = np.ones(b - a, dtype=bool)
        up2 = _protect_sustained(up, _ones, F0_MIN_RUN, F0_NORM_MAX_SHARE)
        dn2 = _protect_sustained(dn, _ones, F0_MIN_RUN, F0_NORM_MAX_SHARE)
        # 下修默认关闭：漏修代价小于误伤真实高音
        if not F0_CONT_DOWN:
            up2 = np.zeros_like(up2)
        else:
            # 开启时仍要求"孤立短块"：两侧邻接帧都贴近局部中位才动手，
            # 与邻近高音相连的一律视为真实旋律放行。
            iso_th = float(lo_th) * float(F0_CONT_ISO)
            keep = np.zeros_like(up2)
            for (x, y) in _voiced_runs(up2):
                if (y - x) > F0_CONT_DOWN_MAXRUN:
                    continue
                pv = (x - 1 >= 0) and abs(d[x - 1]) < iso_th
                nx = (y < len(d)) and abs(d[y]) < iso_th
                if pv and nx:
                    keep[x:y] = True
            up2 = keep
        _F0_LAST["cont_prot"] = _F0_LAST.get("cont_prot", 0) + \
            int(up.sum() - up2.sum()) + int(dn.sum() - dn2.sum())
        if up2.any():
            s[up2] -= 12.0
            n += int(up2.sum())
        if dn2.any():
            s[dn2] += 12.0
            n += int(dn2.sum())
        o[a:b] = np.exp2(s / 12.0)
    return o, n


def subharmonic_down_correct(x, sr, f0, n_sub_out=None):
    """向下修正：估计器锁到高次谐波时，把真基频找回来。
    若 f/2、f/3、f/4 之一的谐波列更完整且基波足够强，则以其为真基频。
    """
    f = np.asarray(f0, dtype=np.float64).copy().reshape(-1)
    if n_sub_out is None:
        n_sub_out = {}
    n_sub_out["sub"] = 0
    if not F0_SUBHARM:
        return f
    try:
        W, fr = _spectrum_of(x, sr)
    except Exception:
        return f
    if W is None:
        return f

    voiced = np.isfinite(f) & (f > 0)
    if int(voiced.sum()) < 8:
        return f

    # 按出现频次缓存，避免对每个候选重复算谱
    cache = {}
    n_sub = 0
    idx = np.where(voiced)[0]
    for i in idx:
        fe = float(f[i])
        key = int(round(fe / 2.0))          # 2Hz 量化做缓存键
        if key in cache:
            fbest = cache[key]
        else:
            fbest = fe
            bs = _series_score(W, fr, fe, sr)
            a_est = _amp_at(W, fr, fe, sr)
            for d in (2, 3, 4):
                c = fe / d
                if c < float(F0_SUBHARM_MIN):
                    break
                sc = _series_score(W, fr, c, sr)
                a_c = _amp_at(W, fr, c, sr)
                # 谐波列更完整 + 次谐波基波不能太弱
                if (sc > bs * float(F0_SUBHARM_MARGIN)
                        and a_c > a_est * float(F0_SUBHARM_AMP)):
                    bs = sc
                    fbest = c
            cache[key] = fbest
        if fbest < fe * 0.9:
            f[i] = fbest
            n_sub += 1
    n_sub_out["sub"] = n_sub
    return f


def install_f0_guard():
    """已禁用：保留空实现以兼容调用点，f0 交回 RVC 原生提取。"""
    logging.info("F0 GUARD: 已禁用(原生 f0 直通)")
    return []


def free_gpu():
    try:
        import torch, gc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        gc.collect()
    except Exception:
        pass


def run_separate(input_path, model_id=None):
    """人声分离。model_id=None 用主分离模型(SEP_MODEL_ID)，可显式指定其他模型。"""
    mid = model_id or SEP_MODEL_ID
    job = uuid.uuid4().hex
    inp_dir   = os.path.join(OUT_DIR, job + "_in")
    vocal_dir = os.path.join(OUT_DIR, job + "_vocal")
    ins_dir   = os.path.join(OUT_DIR, job + "_ins")
    for d in (inp_dir, vocal_dir, ins_dir):
        os.makedirs(d, exist_ok=True)

    shutil.copy(input_path, os.path.join(inp_dir, job + ".wav"))

    out_json = os.path.join(OUT_DIR, job + "_sep.json")
    worker = os.path.join(now_dir, "separate_worker.py")

    cmd = [RUNTIME_PYTHON, "-I", worker,
           "--input-dir="   + inp_dir,
           "--vocal-dir="   + vocal_dir,
           "--ins-dir="     + ins_dir,
           "--model="       + mid,
           "--format="      + SEP_FORMAT,
           "--output-json=" + out_json]
    logging.info("launch separate: %s", " ".join(cmd))

    env = os.environ.copy()
    env["PATH"] = os.path.join(now_dir, "runtime") + os.pathsep + env.get("PATH", "")

    try:
        # 子进程(separate_worker)在中文 Windows 下会输出 GBK 字节，
        # 默认 UTF-8 解码会让 reader 线程抛 UnicodeDecodeError，
        # 进而 proc.stdout 变 None，下面 .strip() 直接崩。
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace",
                              cwd=now_dir, env=env, timeout=3600)
    except subprocess.TimeoutExpired:
        raise RuntimeError("separate timeout after 3600s")

    logging.info("separate rc=%s", proc.returncode)
    if proc.stdout.strip():
        logging.info("separate stdout: %s", proc.stdout[-2000:])
    if proc.stderr.strip():
        logging.info("separate stderr: %s", proc.stderr[-2000:])

    if proc.returncode != 0:
        raise RuntimeError("separate failed (rc=%d): %s" % (
            proc.returncode, proc.stderr[-1000:] or proc.stdout[-1000:]))
    if not os.path.exists(out_json):
        raise RuntimeError("separate json not produced, rc=%d" % proc.returncode)

    with open(out_json, encoding="utf-8") as f:
        result = json.load(f)
    if not result.get("ok"):
        raise RuntimeError("separate failed: " + str(result.get("error", "unknown")))
    return result


def infer_segment(model, seg_path, f0_up_key, f0method, file_index,
                  index_rate, resample_sr, rms_mix_rate, protect):
    t0 = time.time()
    info, audio_out = vc.vc_single(
        SPEAKER_ID, seg_path, f0_up_key, f0method, file_index,
        index_rate, resample_sr, rms_mix_rate, protect)
    ok = isinstance(info, str) and ("成功" in info or "Success" in info)
    if not ok:
        raise RuntimeError("inference returned: " + str(info))

    if isinstance(audio_out, tuple) and len(audio_out) == 2:
        sr, data = audio_out
        data = np.asarray(data)
        if data.dtype != np.int16:
            maxv = np.max(np.abs(data)) or 1
            data = (data / maxv * 32767).clip(-32768, 32767).astype(np.int16)
        # 必须 .copy()：RVC 内部复用输出 buffer
        data = np.ascontiguousarray(data, dtype=np.int16).copy()
    else:
        import soundfile as sf
        data, sr = sf.read(str(audio_out), dtype="int16")
        data = np.ascontiguousarray(np.asarray(data, dtype=np.int16)).copy()

    peak = int(np.max(np.abs(data))) if len(data) else 0
    logging.info("infer done in %.1fs | f0=%s sr=%d len=%d peak=%d",
                 time.time() - t0, f0method, int(sr), len(data), peak)
    return int(sr), data


def infer_segment_auto(model, seg_path, f0_up_key, f0method, file_index,
                       index_rate, resample_sr, rms_mix_rate, protect,
                       seg_samples=0, known_sr=0):
    """主 f0 失败/近静音时自动用备用 f0 重试。静音(peak=0)属正常，不视为失败。"""

    # 静音快通道：整段无声音时直接输出静音
    if known_sr and seg_samples > 0 and SILENT_SKIP:
        try:
            import soundfile as sf
            a, _sr = sf.read(seg_path, dtype="float32")
            if a.ndim > 1:
                a = a.mean(axis=1)
            if len(a) and float(np.max(np.abs(a))) * 32767.0 < SILENT_PEAK_THRESHOLD:
                n = int(round(seg_samples / float(WORK_SR) * float(known_sr)))
                logging.info("silence fast-path: skip infer (%.1fs), emit %d zeros",
                             seg_samples / float(WORK_SR), n)
                return int(known_sr), np.zeros(max(0, n), dtype=np.int16)
        except Exception:
            pass

    order = [f0method]
    if FALLBACK_F0 and FALLBACK_F0 != f0method:
        order.append(FALLBACK_F0)

    best = None
    last_err = None
    for fm in order:
        try:
            sr, data = infer_segment(model, seg_path, f0_up_key, fm, file_index,
                                     index_rate, resample_sr, rms_mix_rate, protect)
            peak = int(np.max(np.abs(data))) if len(data) else 0
            logging.info("f0=%s -> peak=%d", fm, peak)
            if best is None or peak > best[0]:
                best = (peak, sr, data)
            if peak >= SILENT_PEAK_THRESHOLD:
                return sr, data
        except Exception as e:
            last_err = e
            logging.warning("f0=%s raised: %s", fm, e)
            free_gpu()

    if best is not None:
        if best[0] < SILENT_PEAK_THRESHOLD:
            logging.warning("unvoiced/silent: f0=%s peak=%d (<%d) -> keep silence "
                            "(NOT a failure)", f0method, best[0], SILENT_PEAK_THRESHOLD)
        return best[1], best[2]

    out_sr_fb = 40000
    out_len = int(round(seg_samples / float(WORK_SR) * out_sr_fb)) if seg_samples > 0 else 0
    logging.error("all f0 methods raised (last: %s); write %d silence samples", last_err, out_len)
    return out_sr_fb, np.zeros(out_len, dtype=np.int16)


def make_fade(n, kind="cosine"):
    if kind == "cosine":
        return np.sin(np.linspace(0, np.pi / 2, n)) ** 2
    return np.linspace(0.0, 1.0, n)


def blend_overlap(tail, head, n, kind="cosine"):
    n = min(int(n), len(tail), len(head))
    if n <= 1:
        return np.asarray(head, dtype=np.int16)
    fade_in  = make_fade(n, kind)
    fade_out = 1.0 - fade_in
    mixed = (np.asarray(tail[-n:], dtype=np.float32) * fade_out +
             np.asarray(head[:n], dtype=np.float32) * fade_in)
    return mixed.astype(np.int16)


def force_len(data, n):
    """把一维数组的长度强制变成 n：多则截、少则补零。永不返回其他长度。"""
    a = np.asarray(data)
    n = int(n)
    if n <= 0:
        return a[:0].copy()
    if len(a) == n:
        return a
    if len(a) > n:
        return a[:n].copy()
    pad = np.zeros(n - len(a), dtype=a.dtype)
    return np.concatenate([a, pad])


def resize_to(data, n, label=""):
    """把一段音频的长度精确调整为 n 个样本。
    ±1 样本内直接截断/补零，更大差异用 librosa 重采样。"""
    data = np.asarray(data, dtype=np.int16)
    m = len(data)
    if n <= 0:
        return np.zeros(0, dtype=np.int16)
    if m == n:
        return data
    if m == 0:
        return np.zeros(n, dtype=np.int16)
    d = n - m
    if abs(d) <= 1:
        if d < 0:
            return data[:n].copy()
        return np.concatenate(
            [data, np.zeros(d, dtype=np.int16)]).astype(np.int16)
    import librosa
    logging.info("resize %s: %d -> %d samples (%.4f%%)",
                 label, m, n, d * 100.0 / max(m, 1))
    out = librosa.resample(data.astype(np.float32), orig_sr=m, target_sr=n)
    out = out.clip(-32768, 32767).astype(np.int16)
    # 强制精确长度：重采样后截/补到 n，避免广播失败
    if len(out) != n:
        logging.info("resize %s: librosa returned %d, force to %d",
                     label, len(out), n)
        out = force_len(out, n)
    return out


def load_vocal_16k(in_path):
    """读人声 -> 重采样 16k -> 温和归一化到 int16"""
    import librosa
    import soundfile as sf
    with sf.SoundFile(in_path) as f:
        src_sr = f.samplerate
        y = f.read(dtype="float32")
        if y.ndim == 2:
            y = y.mean(axis=1)
    if src_sr != WORK_SR:
        y = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=src_sr, target_sr=WORK_SR)
    y = np.asarray(y, dtype=np.float32)
    if len(y) == 0:
        raise RuntimeError("vocal is empty")
    rms = float(np.sqrt(np.mean(y * y)))
    ay = np.abs(y)
    p995 = float(np.percentile(ay, 99.5)) if len(y) > 10 else float(ay.max())
    peak = float(ay.max()) if len(y) else 0.0
    # 归一化避免硬削波，防止污染 HuBERT 特征
    LIMIT = 32000.0
    sc = 0.0
    if p995 > 1e-6:
        sc = 26000.0 / p995
        if peak * sc > LIMIT and peak > 1e-6:
            sc = LIMIT / peak          # 改用真峰归一化，留 0.7dB 余量
    if sc > 0:
        y = y * sc
    y = np.clip(y, -32767.0, 32767.0).astype(np.int16)
    nclip = int((np.abs(y) >= 32767).sum())
    logging.info("INPUT >>> %s | src_sr=%d len=%d (%.1fs) rms=%.1f peak=%d "
                 "gain=%.2fx 真峰/p99.5=%.2f 削波=%d",
                 os.path.basename(in_path), src_sr, len(y), len(y) / float(WORK_SR),
                 rms, int(np.max(np.abs(y))), sc,
                 (peak / p995) if p995 > 1e-6 else 0.0, nclip)
    return y


def _is_oom(e):
    """判断异常是否为 CUDA 显存不足"""
    try:
        import torch
        if isinstance(e, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    s = str(e).lower()
    return ("out of memory" in s) or ("cuda oom" in s) or ("cublas_status_alloc_failed" in s)


def _concat_parts(d1, d2, sr, xfade_sec=0.05):
    """把 OOM 二分后得到的两个半段接起来（交界处短交叉淡化，避免爆音）"""
    d1 = np.asarray(d1, dtype=np.int16)
    d2 = np.asarray(d2, dtype=np.int16)
    ov = min(int(xfade_sec * sr), len(d1), len(d2))
    if ov <= 1:
        return np.concatenate([d1, d2])
    blended = blend_overlap(d1, d2, ov, CROSS_TYPE)
    return np.concatenate([d1[:-ov], blended, d2[ov:]])


def infer_span(state, y, start, end, idx_label, task_id=None):
    """对 [start, end) 这一段做推理，OOM 时二分降级段长。"""
    import soundfile as sf

    seg_i16 = np.ascontiguousarray(y[start:end], dtype=np.int16)
    seg_file = os.path.join(OUT_DIR, uuid.uuid4().hex + "_seg.wav")
    sf.write(seg_file, seg_i16, WORK_SR, subtype="PCM_16")

    try:
        return infer_segment_auto(
            state["model"], seg_file, state["f0_up_key"], state["f0method"],
            state["file_index"], state["index_rate"], state["resample_sr"],
            state["rms_mix_rate"], state["protect"], seg_samples=(end - start),
            known_sr=int(state.get("out_sr", 0) or 0))
    except Exception as e:
        free_gpu()
        span_sec = (end - start) / float(WORK_SR)
        if not _is_oom(e):
            raise
        depth = state.get("depth", 0)
        if depth >= MAX_SPLIT_DEPTH or span_sec <= MIN_SEGMENT_SEC * 2:
            logging.error("OOM on %.1fs span, cannot split further "
                          "(depth=%d, min=%ds) -> give up this span",
                          span_sec, depth, MIN_SEGMENT_SEC)
            raise
        # OOM 后永久缩小全局段长
        new_len = max(int(MIN_SEGMENT_SEC * WORK_SR), int(state["seg_len"] // 2))
        if new_len < state["seg_len"]:
            logging.warning("OOM detected -> shrink segment %ds -> %ds "
                            "(applies to all following segments)",
                            int(state["seg_len"] / WORK_SR), int(new_len / WORK_SR))
            state["seg_len"] = new_len

        mid = start + (end - start) // 2
        logging.warning("OOM at %s (%.1fs) -> split into 2 x %.1fs and retry",
                        idx_label, span_sec, (mid - start) / float(WORK_SR))
        state["depth"] = depth + 1
        try:
            sr1, d1 = infer_span(state, y, start, mid, idx_label + "a", task_id)
            sr2, d2 = infer_span(state, y, mid, end, idx_label + "b", task_id)
        finally:
            state["depth"] = depth

        if sr1 != sr2 and len(d2):
            import librosa
            d2 = librosa.resample(d2.astype(np.float32), orig_sr=int(sr2),
                                  target_sr=int(sr1))
            d2 = d2.clip(-32768, 32767).astype(np.int16)
        return int(sr1), _concat_parts(d1, d2, int(sr1))
    finally:
        free_gpu()
        try:
            os.remove(seg_file)
        except Exception:
            pass


def process_stream(in_path, model, f0_up_key, f0method, file_index,
                   index_rate, resample_sr, rms_mix_rate, protect,
                   task_id=None, match_sr=None):
    """绝对定位装配：按各段在时间轴上的绝对位置拼接到输出缓冲区。
    首段用于确定输出采样率；段间按权重曲线交叉淡化，首尾不淡入淡出。
    """
    import soundfile as sf

    y = load_vocal_16k(in_path)
    total = len(y)
    if total == 0:
        raise RuntimeError("vocal is empty after load")

    state = {
        "model": model, "f0_up_key": f0_up_key, "f0method": f0method,
        "file_index": file_index, "index_rate": index_rate,
        "resample_sr": resample_sr, "rms_mix_rate": rms_mix_rate,
        "protect": protect,
        "seg_len": int(SEGMENT_SEC * WORK_SR) if SEGMENT_SEC > 0 else total,
        "depth": 0,
    }

    # ---------- ① 先跑第一段，据此确定输出采样率 ----------
    first_end = min(state["seg_len"], total)
    logging.info("PROBE seg0: [0,%d)/%d (%.1fs) f0=%s",
                 first_end, total, first_end / float(WORK_SR), f0method)
    out_sr, first_data = infer_span(state, y, 0, first_end, "seg0", task_id)
    out_sr = int(out_sr)

    ratio     = out_sr / float(WORK_SR)
    total_out = int(round(total * ratio))
    overlap_in = int(OVERLAP_SEC * WORK_SR)
    ov        = int(round(overlap_in * ratio))     # 输出域重叠长度
    if ov < 1:
        ov = 1

    logging.info("[abs] assembly: total_in=%d total_out=%d sr=%d ratio=%.6f ov=%d",
                 total, total_out, out_sr, ratio, ov)

    acc = np.zeros(total_out, dtype=np.float64)
    wgt = np.zeros(total_out, dtype=np.float64)

    def place(i, seg_end, sr, data, label):
        """把一段按其输入区间 [i, seg_end) 叠加到输出缓冲区绝对位置。"""
        data = np.asarray(data, dtype=np.int16)
        if len(data) == 0:
            logging.warning("[abs] %s empty, skipped", label)
            return
        if int(sr) != out_sr:
            import librosa
            data = librosa.resample(data.astype(np.float32),
                                    orig_sr=int(sr), target_sr=out_sr)
            data = data.clip(-32768, 32767).astype(np.int16)

        # 先钳到缓冲区合法范围，再算 need
        o_start = int(round(i * ratio))
        o_end   = int(round(seg_end * ratio))
        if o_start < 0:
            o_start = 0
        if o_end > total_out:
            o_end = total_out
        need = o_end - o_start
        if need <= 0 or o_start >= total_out:
            return
        data = resize_to(data, need, label)
        data = np.asarray(data, dtype=np.float64)
        # 双保险：无论 resize 走哪条分支，长度必须等于 need
        if len(data) != need:
            data = force_len(data, need)

        # 权重曲线：首段不淡入、末段不淡出，中间两头做互补淡化
        w = np.ones(need, dtype=np.float64)
        half = need // 2
        if i > 0:
            fi = min(ov, half)
            if fi > 1:
                w[:fi] = np.sin(np.linspace(0, np.pi / 2.0, fi)) ** 2
        if seg_end < total:
            fo = min(ov, half)
            if fo > 1:
                w[-fo:] = 1.0 - (np.sin(np.linspace(0, np.pi / 2.0, fo)) ** 2)

        acc[o_start:o_end] += data * w
        wgt[o_start:o_end] += w
        logging.info("[abs] %s -> out[%d, %d) len=%d", label, o_start, o_end, need)

    # ---------- ② 装配第一段 ----------
    if DUMP_SEGMENTS and len(first_data):
        try:
            sf.write(os.path.join(OUT_DIR, "dbg_seg_%04d.wav" % 0),
                     np.ascontiguousarray(first_data, dtype=np.int16),
                     out_sr, subtype="PCM_16")
        except Exception:
            pass
    place(0, first_end, out_sr, first_data, "seg0")

    if task_id:
        with _tasks_lock:
            _tasks[task_id]["progress"] = min(95, int(20 + 75 * first_end / max(total, 1)))

    # ---------- ③ 装配其余各段 ----------
    idx = 1
    i = first_end - overlap_in
    while i < total and first_end < total:
        end = min(i + state["seg_len"], total)
        logging.info("segment %d: [%d,%d)/%d (%.1fs) f0=%s seg_len=%ds",
                     idx, i, end, total, (end - i) / float(WORK_SR),
                     f0method, int(state["seg_len"] / WORK_SR))
        seg_sr, seg_data = infer_span(state, y, i, end, "seg%d" % idx, task_id)

        if DUMP_SEGMENTS and len(seg_data):
            try:
                sf.write(os.path.join(OUT_DIR, "dbg_seg_%04d.wav" % idx),
                         np.ascontiguousarray(seg_data, dtype=np.int16),
                         int(seg_sr), subtype="PCM_16")
            except Exception:
                pass

        place(i, end, seg_sr, seg_data, "seg%d" % idx)

        if task_id:
            with _tasks_lock:
                _tasks[task_id]["progress"] = min(95, int(20 + 75 * end / max(total, 1)))

        if end >= total:
            break
        i = end - overlap_in
        idx += 1

    logging.info("all %d segments done", idx + 1)

    # ---------- ④ 按权重归一化 ----------
    nz = wgt > 1e-9
    out = np.zeros(total_out, dtype=np.float64)
    out[nz] = acc[nz] / wgt[nz]
    out = np.clip(out, -32768, 32767).astype(np.int16)
    covered = int(nz.sum())
    logging.info("[abs] covered %d/%d samples (%.2f%%)",
                 covered, total_out, covered * 100.0 / max(total_out, 1))

    # ---------- ⑤ 与伴奏采样率对齐 ----------
    sr_out = out_sr
    if match_sr and int(match_sr) > 0 and int(match_sr) != out_sr:
        import librosa
        logging.info("[resample] final %d -> %d (match instrumental)", out_sr, int(match_sr))
        out = librosa.resample(out.astype(np.float32),
                               orig_sr=out_sr, target_sr=int(match_sr))
        out = np.clip(out, -32768, 32767).astype(np.int16)
        sr_out = int(match_sr)

    final_path = os.path.join(OUT_DIR, uuid.uuid4().hex + "_final.wav")
    with sf.SoundFile(final_path, mode="w", samplerate=sr_out,
                      channels=1, subtype="PCM_16") as w:
        w.write(np.ascontiguousarray(out, dtype=np.int16))

    logging.info("FINAL >>> %s | sr=%d len=%d (%.2fs) peak=%d",
                 os.path.basename(final_path), sr_out, len(out),
                 len(out) / float(sr_out),
                 int(np.max(np.abs(out))) if len(out) else 0)
    return final_path


def run_task(task_id, in_path, model, f0method, f0_up_key, file_index,
             index_rate, protect, resample_sr, rms_mix_rate, do_separate,
             auto_pitch=False, force_gender=None, octave_semi=None):
    # 注册为活跃任务，清理线程会跳过本任务的所有文件
    with _active_lock:
        _active_ids.add(task_id)
    try:
        import soundfile as _sf
        vocal_path = in_path
        ins_name = None
        ins_sr = None

        if do_separate:
            with _tasks_lock:
                _tasks[task_id]["stage"] = "separating"
                _tasks[task_id]["progress"] = 5
            sep = run_separate(in_path)
            free_gpu()

            vocal_src = sep.get("vocals")
            ins_src   = sep.get("instrumental")
            vocal_name = None
            if vocal_src and os.path.exists(vocal_src):
                vocal_name = task_id + "_vocal.wav"
                shutil.copy(vocal_src, os.path.join(OUT_DIR, vocal_name))
                vocal_path = os.path.join(OUT_DIR, vocal_name)
                logging.info("vocal -> %s (from %s)", vocal_name, os.path.basename(vocal_src))
            if ins_src and os.path.exists(ins_src):
                ins_name = task_id + "_ins.wav"
                shutil.copy(ins_src, os.path.join(OUT_DIR, ins_name))
                logging.info("ins   -> %s (from %s)", ins_name, os.path.basename(ins_src))
                try:
                    ins_sr = int(_sf.info(os.path.join(OUT_DIR, ins_name)).samplerate)
                    logging.info("instrumental sample rate = %d", ins_sr)
                except Exception as e:
                    logging.warning("cannot read instrumental sr: %s", e)
                    ins_sr = None

            with _tasks_lock:
                _tasks[task_id]["vocal"]        = vocal_name
                _tasks[task_id]["instrumental"] = ins_name
                _tasks[task_id]["progress"]     = 15

        # bs 分离人声仅作判据 ro 与混音系数参照；补洞源用原曲
        patch_orig_path = None
        if do_separate and ORIG_PATCH:
            try:
                with _tasks_lock:
                    _tasks[task_id]["stage"] = "separating_patch"
                bsep = run_separate(in_path, model_id=ORIG_PATCH_MODEL)
                bv = bsep.get("vocals")
                if bv and os.path.exists(bv):
                    patch_orig_path = os.path.join(OUT_DIR, task_id + "_patch_orig.wav")
                    shutil.copy(bv, patch_orig_path)
                    logging.info("orig-patch source -> %s (bs=%s)",
                                 os.path.basename(patch_orig_path), ORIG_PATCH_MODEL)
                free_gpu()
            except Exception as e:
                logging.warning("orig-patch bs separate failed (skip patch): %s", e)
                patch_orig_path = None

        # 自动变调判定在分离之后，分析人声轨
        F0_SONG_SHIFT[0] = 0          # 每首歌开始前重置
        if octave_semi is not None:
            # 手动模式：由 RVC_OCTAVE / 表单 octave 指定
            _base = f0_up_key
            f0_up_key = int(_base) + int(octave_semi)
            F0_SONG_SHIFT[0] = 0
            logging.info("OCTAVE MANUAL: 手动抬 %+d 半音（%+.2f 个八度）"
                         "-> pitch %+d -> %+d，未走自动判定",
                         int(octave_semi),
                         (int(octave_semi) / 12.0),
                         int(_base), int(f0_up_key))
            if int(octave_semi) == 0:
                logging.info("OCTAVE MANUAL: 当前为『不抬八度』。"
                             "男声源若音高偏低，把 RVC_OCTAVE 设为 1 再重启服务")
        elif auto_pitch:
            try:
                computed, src_f0, gender, f0_lo, f0_hi, conf = plan_pitch_for_song(
                    vocal_path, model, force_gender=force_gender)
                gtxt = {"male": "男声", "female": "女声"}.get(gender, "未知")
                if computed is None:
                    logging.info("AUTO PITCH: 人声轨未测到可信基频(置信%.2f)，沿用 pitch=%d",
                                 conf or 0.0, f0_up_key)
                else:
                    land = src_f0 * (2.0 ** (computed / 12.0)) if src_f0 > 0 else 0.0
                    _c_lo, _c_hi = comfort_zone(f0_lo, f0_hi)
                    _sp = _F0_SPAN_LAST[0]
                    _sp_txt = ""
                    if _sp:
                        _sp_txt = " 旋律[p10=%.0f p50=%.0f p90=%.0f]" % (
                            _sp[0], _sp[1], _sp[2])
                    logging.info("AUTO PITCH: 判定=%s(仅标签) 源f0=%.1fHz "
                                 "舒适区[%.0f,%.0f] 音域[%.0f,%.0f] 置信%.2f%s "
                                 "-> 全程 pitch %+d（中途不变）落点≈%.0fHz "
                                 "[策略: 按舒适音域决定，性别不参与]",
                                 gtxt, src_f0, _c_lo, _c_hi, f0_lo, f0_hi,
                                 conf or 0.0, _sp_txt, computed, land)
                    f0_up_key = computed
                    # 整首歌音域锚定：算一次，各段共用
                    _sh, _land2 = plan_octave_shift(src_f0, computed, f0_lo, f0_hi)
                    F0_SONG_SHIFT[0] = int(_sh)
                    if _sh:
                        logging.info(
                            "F0 ANCHOR: 整首落点%.0fHz 偏离模型音域[%.0f,%.0f] "
                            "-> 全程平移 %+d 个八度（新落点%.0fHz，已回域内）",
                            land, f0_lo, f0_hi, _sh, _land2)
                    else:
                        logging.info("F0 ANCHOR: 整首落点%.0fHz 在模型音域"
                                     "[%.0f,%.0f] 合理范围内 -> 不平移",
                                     land, f0_lo, f0_hi)
                    # 大跨度升调时适度降低 protect
                    if computed >= 6 and protect > 0.28:
                        logging.info("AUTO PITCH: 大跨度假声 protect %.2f -> %.2f",
                                     protect, 0.28)
                        protect = 0.28
                with _tasks_lock:
                    rec = _tasks.get(task_id)
                    if rec is not None:
                        rec["gender"] = gender
                        rec["src_f0"] = src_f0
            except Exception as e:
                logging.warning("AUTO PITCH 异常，沿用 pitch=%d: %s", f0_up_key, e)

        # 诊断覆盖：RVC_PITCH_OVERRIDE 优先
        if PITCH_OVERRIDE is not None and int(f0_up_key) != int(PITCH_OVERRIDE):
            logging.info("PITCH OVERRIDE: %+d -> 强制 %+d 半音",
                         int(f0_up_key), int(PITCH_OVERRIDE))
            f0_up_key = int(PITCH_OVERRIDE)
        # 大跨度升调时适度降低 protect
        if int(f0_up_key) >= 6 and protect > 0.28:
            logging.info("PITCH: 大跨度假声 protect %.2f -> %.2f", protect, 0.28)
            protect = 0.28

        # 大跨度变调时自动降低 index_rate
        if AUTO_INDEX_RATE and abs(f0_up_key) >= INDEX_DROP_MIN_KEY \
                and index_rate > INDEX_DROP_TO:
            logging.info("AUTO INDEX: |pitch|=%d >= %d -> index_rate %.2f -> %.2f "
                         "(大跨度变调，降低检索权重以避免掉八度)",
                         abs(f0_up_key), INDEX_DROP_MIN_KEY, index_rate, INDEX_DROP_TO)
            index_rate = INDEX_DROP_TO

        with _tasks_lock:
            _tasks[task_id]["stage"] = "converting"
            _tasks[task_id]["progress"] = 20

        logging.info("PARAMS model=%s f0=%s pitch=%d index=%s index_rate=%.2f "
                     "protect=%.2f rms_mix=%.2f segment_sec=%d",
                     model, f0method, f0_up_key, file_index, index_rate,
                     protect, rms_mix_rate, SEGMENT_SEC)
        if not file_index:
            logging.warning("NO INDEX: 没找到 %s.index（应在 assets\\indices\\ 或 logs\\），"
                            "index_rate=%.2f 完全不生效，音色相似度会明显下降",
                            model.replace(".pth", ""), index_rate)

        final = process_stream(vocal_path, model, f0_up_key, f0method, file_index,
                               index_rate, resample_sr, rms_mix_rate, protect,
                               task_id, match_sr=ins_sr)

        # QC 自动补丁（窗口级 F0 注入，自动检索 4:3 误读窗口，无需手工配置）：
        # 排在 pitchfix 之前，先修确定的 4:3 段，再由 pitchfix 做音符级复核。
        if QC_AUTO and os.path.exists(final) and os.path.exists(vocal_path):
            try:
                with _tasks_lock:
                    _tasks[task_id]["stage"] = "qc_auto"
                    _tasks[task_id]["progress"] = 92
                qc_out = os.path.join(OUT_DIR, task_id + "_qc_auto.wav")
                qc_worker = os.path.join(now_dir, "tools", "qc_auto.py")
                if not os.path.exists(qc_worker):
                    raise RuntimeError("缺少 tools/qc_auto.py")
                qc_ref = patch_orig_path if (patch_orig_path
                                             and os.path.exists(patch_orig_path)) else vocal_path
                qccmd = [RUNTIME_PYTHON, "-I", qc_worker,
                         "--orig-voc=" + qc_ref,
                         "--cover=" + final,
                         "--out=" + qc_out,
                         "--model=" + model,
                         "--rvc-root=" + now_dir,
                         "--report=" + os.path.join(OUT_DIR, task_id + "_qc_auto.json")]
                qcenv = os.environ.copy()
                qcenv["PATH"] = os.path.join(now_dir, "runtime") + os.pathsep + qcenv.get("PATH", "")
                qcr = subprocess.run(qccmd, capture_output=True, text=True,
                                     encoding="utf-8", errors="replace",
                                     cwd=now_dir, env=qcenv, timeout=QC_AUTO_TIMEOUT)
                logging.info("qc_auto worker: %s", (qcr.stdout or "").strip()[-700:])
                if qcr.returncode == 0 and os.path.exists(qc_out):
                    final = qc_out
                    logging.info("QC_AUTO ready -> %s", os.path.basename(qc_out))
                    try:
                        _qs = json.load(open(os.path.join(
                            OUT_DIR, task_id + "_qc_auto.json"), encoding="utf8"))
                        logging.info("QC_AUTO stats: windows=%s sec=%ss",
                                     len(_qs.get("windows", [])), _qs.get("total_sec"))
                    except Exception:
                        pass
                else:
                    logging.warning("qc_auto 未产出，保持原翻唱轨: %s",
                                    (qcr.stderr or "").strip()[-400:])
            except Exception as e:
                logging.warning("qc_auto 异常（保持原翻唱轨）: %s", e)

        # 音高自动校准（pitchfix）：只改确定唱错的音符，其余样本逐位保留。
        # 输入 = RVC 翻唱人声轨，参照 = 原唱分离人声（优先 bs 分离，更干净）。
        if PITCHFIX and os.path.exists(final) and os.path.exists(vocal_path):
            try:
                with _tasks_lock:
                    _tasks[task_id]["stage"] = "pitchfix"
                    _tasks[task_id]["progress"] = 93
                pf_out = os.path.join(OUT_DIR, task_id + "_pitchfix.wav")
                pf_worker = os.path.join(now_dir, "pitchfix_worker.py")
                if not os.path.exists(pf_worker):
                    raise RuntimeError("缺少 pitchfix_worker.py")
                orig_ref = patch_orig_path if (patch_orig_path
                                               and os.path.exists(patch_orig_path)) else vocal_path
                pfcmd = [RUNTIME_PYTHON, "-I", pf_worker,
                         "--cover=" + final,
                         "--orig-vocal=" + orig_ref,
                         "--source-vocal=" + vocal_path,
                         "--model=" + model,
                         "--out=" + pf_out,
                         "--report=" + os.path.join(OUT_DIR, task_id + "_pitchfix.json"),
                         "--json=" + os.path.join(OUT_DIR, task_id + "_pitchfix_status.json"),
                         "--cache-dir=" + PITCHFIX_CACHE,
                         "--lang=" + PITCHFIX_LANG,
                         "--passes=" + str(PITCHFIX_PASSES),
                         "--threads=" + str(PITCHFIX_THREADS)]
                if PITCHFIX_GAME:
                    pfcmd.append("--game-model=" + PITCHFIX_GAME)
                if PITCHFIX_PROTECT:
                    pfcmd.append("--protect=" + PITCHFIX_PROTECT)
                pfenv = os.environ.copy()
                pfenv["PATH"] = os.path.join(now_dir, "runtime") + os.pathsep + pfenv.get("PATH", "")
                pfr = subprocess.run(pfcmd, capture_output=True, text=True,
                                     encoding="utf-8", errors="replace",
                                     cwd=now_dir, env=pfenv, timeout=PITCHFIX_TIMEOUT)
                logging.info("pitchfix worker: %s", (pfr.stdout or "").strip()[-700:])
                if pfr.returncode == 0 and os.path.exists(pf_out):
                    if not GOLDFLOW:
                        final = pf_out
                    logging.info("PITCHFIX ready -> %s (goldflow=%s)" % (
                        os.path.basename(pf_out), GOLDFLOW))
                    try:
                        _st = json.load(open(os.path.join(
                            OUT_DIR, task_id + "_pitchfix_status.json"), encoding="utf8"))
                        logging.info("PITCHFIX stats: fixes=%s pct=%s%% sec=%ss cached=%s",
                                     _st.get("fixes"), _st.get("pct"),
                                     _st.get("sec"), _st.get("cached"))
                    except Exception:
                        pass
                else:
                    logging.warning("pitchfix 未产出，保持原翻唱轨: %s",
                                    (pfr.stderr or "").strip()[-400:])
            except Exception as e:
                logging.warning("pitchfix 异常（保持原翻唱轨）: %s", e)

        # 金标准闸门链路：全曲 F0 参考池自动检索 → 注入（双验收）→ 严格替换 → 改动量闸门
        # pitchfix 上面已跑，仅用于生成 GAME 音符缓存；这里从 RVC 原始轨重新开始。
        if (GOLDFLOW and os.path.exists(final) and ins_name
                and patch_orig_path and os.path.exists(patch_orig_path)):
            try:
                with _tasks_lock:
                    _tasks[task_id]["stage"] = "goldflow"
                    _tasks[task_id]["progress"] = 96
                gf_out = os.path.join(OUT_DIR, task_id + "_goldflow.wav")
                gf_worker = os.path.join(now_dir, "goldflow_worker.py")
                if not os.path.exists(gf_worker):
                    raise RuntimeError("缺少 goldflow_worker.py")
                gf_ref = (patch_orig_path if os.path.exists(patch_orig_path)
                          else vocal_path)
                gfcmd = [RUNTIME_PYTHON, "-I", gf_worker,
                         "--cover=" + final,
                         "--orig-voc=" + gf_ref,
                         "--ins=" + os.path.join(OUT_DIR, ins_name),
                         "--raw=" + patch_orig_path,
                         "--out=" + gf_out,
                         "--json=" + os.path.join(OUT_DIR, task_id + "_goldflow_status.json"),
                         "--cache-dir=" + PITCHFIX_CACHE,
                         "--model=" + model,
                         "--max-change-pct=" + GOLDFLOW_MAX_CHANGE,
                         "--max-replace-pct=" + GOLDFLOW_MAX_REPLACE,
                         "--runtime-python=" + RUNTIME_PYTHON]
                gfenv = os.environ.copy()
                gfenv["PATH"] = os.path.join(now_dir, "runtime") + os.pathsep + gfenv.get("PATH", "")
                gfr = subprocess.run(gfcmd, capture_output=True, text=True,
                                     encoding="utf-8", errors="replace",
                                     cwd=now_dir, env=gfenv, timeout=GOLDFLOW_TIMEOUT)
                logging.info("goldflow worker: %s", (gfr.stdout or "").strip()[-700:])
                if gfr.returncode == 0 and os.path.exists(gf_out):
                    final = gf_out
                    with _tasks_lock:
                        _tasks[task_id]["instrumental"] = None
                    logging.info("GOLDFLOW ready -> %s", os.path.basename(gf_out))
                else:
                    logging.warning("goldflow 未产出，保持 RVC 原轨: %s",
                                    (gfr.stderr or "").strip()[-400:])
            except Exception as e:
                logging.warning("goldflow 异常（保持 RVC 原轨）: %s", e)

        # 原唱补洞：worker 内部混音 + 成品域原曲替换
        if (ORIG_PATCH and not GOLDFLOW and patch_orig_path
                and os.path.exists(patch_orig_path) and ins_name):
            try:
                with _tasks_lock:
                    _tasks[task_id]["stage"] = "patching"
                    _tasks[task_id]["progress"] = 95
                patched = os.path.join(OUT_DIR, task_id + "_final_patched.wav")
                pworker = os.path.join(now_dir, "orig_patch_worker.py")
                pcmd = [RUNTIME_PYTHON, "-I", pworker,
                        "--cover="   + final,
                        "--raw="     + in_path,
                        "--ins="     + os.path.join(OUT_DIR, ins_name),
                        "--orig="    + patch_orig_path,
                        "--out="     + patched,
                        "--ratio="   + str(ORIG_PATCH_RATIO),
                        "--json="    + os.path.join(OUT_DIR, task_id + "_patch.json")]
                penv = os.environ.copy()
                penv["PATH"] = os.path.join(now_dir, "runtime") + os.pathsep + penv.get("PATH", "")
                prc = subprocess.run(pcmd, capture_output=True, text=True,
                                     encoding="utf-8", errors="replace",
                                     cwd=now_dir, env=penv, timeout=1800)
                logging.info("orig-patch worker: %s", prc.stdout.strip()[-500:])
                if prc.returncode == 0 and os.path.exists(patched):
                    final = patched
                    # 成品已含伴奏：清空伴奏字段，让桌宠直接播放成品（避免二次混音）
                    with _tasks_lock:
                        _tasks[task_id]["instrumental"] = None
                    logging.info("V6 final ready (with backing), instrumental cleared")
                else:
                    logging.warning("orig-patch failed, keep split cover+ins: %s",
                                    prc.stderr.strip()[-500:])
            except Exception as e:
                logging.warning("orig-patch exception (keep split cover+ins): %s", e)

        with _tasks_lock:
            _tasks[task_id]["status"] = "done"
            _tasks[task_id]["result"] = os.path.basename(final)
    except Exception as e:
        logging.exception("task %s failed", task_id)
        with _tasks_lock:
            _tasks[task_id]["status"] = "error"
            _tasks[task_id]["error"] = str(e)
    finally:
        # 记录完成时间，成品在下载窗口内受保护
        with _tasks_lock:
            rec = _tasks.get(task_id)
            if rec is not None:
                rec["finished_at"] = time.time()
        # 移出活跃集合，避免文件被永久保护
        with _active_lock:
            _active_ids.discard(task_id)
        free_gpu()
        try: os.remove(in_path)
        except Exception: pass


@app.route("/", methods=["GET", "HEAD"])
@app.route("/web", methods=["GET", "HEAD"])
def web_ui():
    """自包含网页入口：无需桌宠本体，浏览器直接翻唱。"""
    p = os.path.join(now_dir, "web", "index.html")
    if not os.path.isfile(p):
        return "web/index.html not found", 404
    return send_file(p, mimetype="text/html")


@app.route("/models", methods=["GET", "HEAD"])
def models():
    try:
        names = sorted(f for f in os.listdir(os.environ["weight_root"]) if f.endswith(".pth"))
    except Exception:
        names = []
    return jsonify(names)


# ==================== 自动变调：整首歌一次性判定 ====================
# 分析对象为分离后的人声轨；全曲聚合后一次定调，整首共用一个 f0_up_key。
# 是否抬八度取决于源音高是否落在模型舒适音域内，性别仅作日志标签。
AUTO_PITCH_DEFAULT = os.environ.get("RVC_AUTO_PITCH", "1") in ("1", "true", "True")

# ---------- 八度模式 ----------
# RVC_OCTAVE_MODE=manual（默认）：不跑自动判定，直接用 RVC_OCTAVE
# RVC_OCTAVE_MODE=auto          ：走 plan_pitch_for_song 自动判定
# RVC_OCTAVE  单位=档：1=抬一档 0=不抬 -1=降一档
# RVC_OCTAVE_SEMI 单位=半音，与八度叠加
# 最终 pitch = 表单 pitch + RVC_OCTAVE*RVC_OCTAVE_STEP + RVC_OCTAVE_SEMI
# 也可通过表单字段 octave / octave_semi 指定（优先于环境变量）
OCTAVE_MODE = os.environ.get("RVC_OCTAVE_MODE", "manual").strip().lower()
# 一档对应的半音数
OCTAVE_STEP = int(float(os.environ.get("RVC_OCTAVE_STEP", "8")))
if OCTAVE_STEP <= 0:
    OCTAVE_STEP = 8
_env_oct = os.environ.get("RVC_OCTAVE", "").strip()
_env_oct_semi = os.environ.get("RVC_OCTAVE_SEMI", "").strip()
try:
    MANUAL_OCTAVE = int(float(_env_oct)) if _env_oct else 0
except Exception:
    MANUAL_OCTAVE = 0
try:
    MANUAL_OCTAVE_SEMI = int(float(_env_oct_semi)) if _env_oct_semi else 0
except Exception:
    MANUAL_OCTAVE_SEMI = 0

# 各模型的舒适音域 (低, 高)，单位 Hz。
# 不确定就填典型值：女声 (170, 275)，男声 (90, 170)
MODEL_F0_RANGE = {
    "mako.pth": (250.0, 570.0),
}
# 基于 lo/hi 的兜底判断反映模型真实音域，可用 RVC_MODEL_F0_RANGE 覆盖
_rng_override = os.environ.get("RVC_MODEL_F0_RANGE", "").strip()
if _rng_override:
    try:
        _lo_o, _hi_o = [float(x) for x in _rng_override.split(",")[:2]]
        if _hi_o > _lo_o > 0:
            MODEL_F0_RANGE[DEFAULT_MODEL] = (_lo_o, _hi_o)
    except Exception:
        pass
DEFAULT_F0_LOW  = float(os.environ.get("RVC_F0_LOW",  "250"))
DEFAULT_F0_HIGH = float(os.environ.get("RVC_F0_HIGH", "570"))

# 变调上限：升调最多 +12，降调最多 -5
AUTO_PITCH_MAX_UP   = int(os.environ.get("RVC_AUTO_PITCH_MAX_UP",   "14"))
AUTO_PITCH_MAX_DOWN = int(os.environ.get("RVC_AUTO_PITCH_MAX_DOWN", "-6"))
# 必须覆盖整首歌，避免只测到前奏伴奏的"基频"
AUTO_PITCH_SCAN_SEC     = float(os.environ.get("RVC_AUTO_PITCH_SCAN", "300"))
AUTO_PITCH_WINDOW_SEC   = float(os.environ.get("RVC_AUTO_PITCH_WINDOW", "10"))
AUTO_PITCH_HOP_SEC      = float(os.environ.get("RVC_AUTO_PITCH_HOP", "7"))
AUTO_PITCH_MAX_WINDOWS  = int(os.environ.get("RVC_AUTO_PITCH_WINDOWS", "10"))
AUTO_PITCH_MIN_SEC      = float(os.environ.get("RVC_AUTO_PITCH_MIN_SEC", "3"))
# 诊断用：强制指定变调半音数，绕过自动判定
_env_po = os.environ.get("RVC_PITCH_OVERRIDE", "").strip()
PITCH_OVERRIDE = int(_env_po) if _env_po else None
# 静音帧 RMS 门槛（低于此不参与 f0 统计）
SILENT_RMS        = float(os.environ.get("RVC_SILENT_RMS", "0.004"))
# 八度判据（线性域奇次/偶次能量比）
#   低于 MIX_OE_RATIO -> 判定为"残留低频 + 人声"两条音列叠加，真基频在 2 倍处
MIX_OE_RATIO      = float(os.environ.get("RVC_MIX_OE_RATIO", "0.45"))
#   高于 SUB_OE_RATIO -> 判定真基频在 c/2（修男声基频弱被判成 2 倍频）
SUB_OE_RATIO      = float(os.environ.get("RVC_SUB_OE_RATIO", "0.80"))
#   降八度时的额外要求：c/2 的谐波拟合不能比 c 差太多(dB)
SUB_FIT_TOL_DB    = float(os.environ.get("RVC_SUB_FIT_TOL", "3.0"))
#   降八度时 c/2 处的线性幅度至少是 c 处的这个比例
SUB_FUND_RATIO    = float(os.environ.get("RVC_SUB_FUND_RATIO", "0.35"))
SUB_OCTAVE_ENABLE = os.environ.get("RVC_SUB_OCTAVE", "0") in ("1", "true", "True")
# f0 搜索下限(Hz)。设为 78 而非 60：低于 ~80Hz 基本不是人声基频(贝斯歌手下限)，
# 过滤掉它可以顺带挡掉与人声不构成谐波关系的残留低频。
F0_SEARCH_MIN     = float(os.environ.get("RVC_F0_SEARCH_MIN", "78"))
F0_SEARCH_MAX     = float(os.environ.get("RVC_F0_SEARCH_MAX", "400"))
# 目标落点避开音域边缘
COMFORT_MARGIN    = float(os.environ.get("RVC_COMFORT_MARGIN", "0.18"))
# 主音区【众数】估计的直方图带宽(半音)。0.5~1.0 为宜；
# 调小 -> 峰更尖、抗离群更强，但帧少时可能抖；调大 -> 更平滑但容易被离群段拉走
MODE_BW_SEMI      = float(os.environ.get("RVC_MODE_BW", "0.5"))
# 找到密度峰后，在峰附近 ±N 半音内再取中位（比直接用 bin 中心稳）
MODE_REFINE_SEMI  = float(os.environ.get("RVC_MODE_REFINE", "1.0"))
# 峰值密度占比达到多少算"主音区明确"(用于置信度显示，不参与门控)
MODE_SHARE_FULL   = float(os.environ.get("RVC_MODE_SHARE_FULL", "0.15"))
# 男转女时落点略偏向音域上半区
MALE_TARGET_BIAS_SEMI = float(os.environ.get("RVC_MALE_TARGET_BIAS", "0.5"))
# 日志提示用
MALE_F0_HZ          = 160.0

# ---------- 舒适音域驱动的八度决策 ----------
RANGE_DECIDE = os.environ.get("RVC_RANGE_DECIDE", "1") in ("1", "true", "True")
# 抬调后旋律高端(p90)允许冲到模型硬上沿 hi 的多少倍。1.0 = 严格不超。
# 设 >1（如 1.15）可容忍副歌略微出域，换取主歌落点更接近舒适区中心。
RANGE_TOP_SLACK = float(os.environ.get("RVC_RANGE_TOP_SLACK", "1.0"))
# 源音高高于舒适区上沿时是否允许往下压，默认 0 = 不动
RANGE_ALLOW_DOWN = os.environ.get("RVC_RANGE_ALLOW_DOWN", "0") in ("1", "true", "True")

# ---------- 源音高八度上推的收敛 ----------
OCT_PUSH_ENABLE = os.environ.get("RVC_OCT_PUSH", "1") in ("1", "true", "True")
OCT_PUSH_MAX    = int(os.environ.get("RVC_OCT_PUSH_MAX", "1"))
RANGE_COVER_DECIDE = os.environ.get("RVC_RANGE_COVER", "1") in ("1", "true", "True")

# 性别分界只用于日志标签，不决定 pitch
GENDER_SPLIT_HZ = float(os.environ.get("RVC_GENDER_SPLIT", "165"))
# 临界迟滞带(Hz)：落在此带内时沿用上一次判定，避免临界反复横跳
GENDER_HYST_HZ  = float(os.environ.get("RVC_GENDER_HYST", "10"))
# 强制判定：auto / male / female。判不准时可临时写死验证
#   （例：set RVC_FORCE_GENDER=male && 启动服务.bat）
FORCE_GENDER    = os.environ.get("RVC_FORCE_GENDER", "auto").strip().lower()
# 女声免动调：落在宽容区内一律不干预
FEMALE_FREE_LO = float(os.environ.get("RVC_FEMALE_FREE_LO", "0.80"))
FEMALE_FREE_HI = float(os.environ.get("RVC_FEMALE_FREE_HI", "1.18"))
# 女声变调落点：抬到下沿*该系数 / 压到上沿*该系数。1.05 = 刚进音域一点点。
FEMALE_TARGET_MUL = float(os.environ.get("RVC_FEMALE_TARGET_MUL", "1.05"))

MALE_OCTAVE_SEMI = int(os.environ.get("RVC_MALE_OCTAVE", "12"))   # 男声固定抬多少半音
FEMALE_PITCH_SEMI = int(os.environ.get("RVC_FEMALE_PITCH", "0"))  # 女声固定值(默认0=不动调)
# 男声判定后是否记录落点超限检查
MALE_LOG_RANGE   = os.environ.get("RVC_MALE_LOG_RANGE", "1") in ("1", "true", "True")
# 八度落点超过音域上沿时改为主音区对齐音域中心
MALE_FIT_MUL     = float(os.environ.get("RVC_MALE_FIT_MUL", "0.95"))
MALE_OCTAVE_STRICT = os.environ.get("RVC_MALE_OCTAVE_STRICT", "0") in ("1", "true", "True")


def _resample_linear(y, src_sr, dst_sr):
    """无 librosa 时的线性重采样兜底"""
    if src_sr == dst_sr:
        return y
    n = int(len(y) * float(dst_sr) / float(src_sr))
    if n < 1:
        return y
    idx = np.linspace(0, len(y) - 1, n).astype(np.float64)
    i0 = np.floor(idx).astype(np.int64)
    i1 = np.minimum(i0 + 1, len(y) - 1)
    frac = idx - i0
    return (y[i0] * (1.0 - frac) + y[i1] * frac).astype(np.float32)


def _read_mono_16k(path, max_sec=AUTO_PITCH_SCAN_SEC):
    """读音频 -> 单声道 16k，只取前 max_sec 秒。失败返回 (None, None)。"""
    y = sr = None
    try:
        import soundfile as sf
        y, sr = sf.read(path, dtype="float32")
    except Exception:
        try:                                   # 兜底：标准库 wave（PCM wav 足够）
            import wave as _wave
            with _wave.open(path, "rb") as w:
                sr = w.getframerate()
                nch = w.getnchannels()
                raw = w.readframes(w.getnframes())
            a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            if nch > 1:
                a = a.reshape(-1, nch).mean(axis=1)
            y, sr = a, sr
        except Exception as e:
            logging.warning("AUTO PITCH: 无法读取音频: %s", e)
            return None, None
    if y is None:
        return None, None
    if getattr(y, "ndim", 1) > 1:
        y = y.mean(axis=1)
    y = np.asarray(y, dtype=np.float32)
    if sr != 16000:
        try:
            import librosa
            y = librosa.resample(y, orig_sr=sr, target_sr=16000)
        except Exception:
            y = _resample_linear(y, sr, 16000)
        sr = 16000
    n = len(y)
    lim = int(max_sec * 16000)
    if n > lim:
        y = y[:lim]
    if len(y) < int(AUTO_PITCH_MIN_SEC * 16000):
        return None, None
    return y, sr



def _prom(seg, sr, nfft=4096, smooth_hz=70.0):
    """短帧幅度谱 -> (减去中值包络的谐波突出度 dB, 线性幅度谱, bin 宽度)"""
    if len(seg) < nfft:
        return None, None, 0.0
    mag = np.abs(np.fft.rfft(seg * np.hanning(nfft)))
    dB = 20.0 * np.log10(mag + 1e-10)
    binhz = float(sr) / nfft
    k = max(3, int(round(smooth_hz / binhz)) | 1)
    pad = np.pad(dB, (k // 2, k // 2), mode="edge")
    try:    # numpy>=1.20
        env = np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)
    except AttributeError:                       # 老版本 numpy 兜底
        ker = np.ones(k) / k
        env = np.convolve(pad, ker, mode="valid")
        env = env[:len(dB)]
    return dB - env, mag, binhz


def _at(prom, binhz, f):
    """某频率处的谐波突出度(dB)，取 ±1 bin 最大值"""
    nb = len(prom)
    b = int(round(f / binhz))
    if b < 1 or b >= nb - 1:
        return -30.0
    return float(max(prom[b - 1], prom[b], prom[b + 1]))


def _clipdb(v, lo=-8.0, hi=12.0):
    return float(min(hi, max(lo, v)))


def _hfit(prom, binhz, f, K=8, ftop=4000.0):
    """候选 f0 的前 K 个谐波平均突出度(dB)。谐波数不足返回 None"""
    K = int(min(K, np.floor(ftop / f)))
    if K < 4:
        return None
    vals = [_clipdb(_at(prom, binhz, k * f)) for k in range(1, K + 1)]
    return float(np.mean(vals))


def _oe_ratio(mag, binhz, f, ftop=4000.0):
    """相邻谐波对的线性幅度比均值：mean( |k*f| / |(k+1)*f| ), k = 1,3,5,7。"""
    def lin(fq):
        b = int(round(fq / binhz))
        if b < 1 or b >= len(mag) - 1:
            return 0.0
        return float(max(mag[b - 1], mag[b], mag[b + 1]))
    rs = []
    for k in (1, 3, 5, 7):
        f2 = (k + 1) * f
        if k * f > ftop or f2 > ftop:
            continue
        hi_ = lin(k * f)
        lo_ = lin(f2)
        if lo_ <= 1e-12:
            continue
        rs.append(hi_ / lo_)
    if len(rs) < 2:
        return None
    return float(np.mean(rs))


# 全曲只判定一次性别，整首共用一个 f0_up_key


def _fund_ratio(mag, binhz, f):
    """基波与二次谐波的线性幅度比 |f| / |2f|。"""
    def lin(fq):
        b = int(round(fq / binhz))
        if b < 1 or b >= len(mag) - 1:
            return 0.0
        return float(max(mag[b - 1], mag[b], mag[b + 1]))
    lo_ = lin(2.0 * f)
    if lo_ <= 1e-12:
        return None
    return lin(f) / lo_


def _prom_from_mag(mag, sr, nfft, smooth_hz=70.0):
    """由（已叠加平均的）线性幅度谱算谐波突出度 dB"""
    dB = 20.0 * np.log10(np.asarray(mag, dtype=np.float64) + 1e-10)
    binhz = float(sr) / nfft
    k = max(3, int(round(smooth_hz / binhz)) | 1)
    pad = np.pad(dB, (k // 2, k // 2), mode="edge")
    try:                                    # numpy >= 1.20
        env = np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)
    except AttributeError:                  # 老版本 numpy 兜底
        ker = np.ones(k) / k
        env = np.convolve(pad, ker, mode="valid")[:len(dB)]
    return dB - env, binhz


def _window_starts(n, sr):
    """窗口起点：均匀铺满整首歌，而不是只看开头"""
    win = int(AUTO_PITCH_WINDOW_SEC * sr)
    hop = int(AUTO_PITCH_HOP_SEC * sr)
    if win <= 0 or n <= win:
        return [0]
    starts = list(range(0, n - win + 1, max(1, hop)))
    if len(starts) > AUTO_PITCH_MAX_WINDOWS:
        idx = np.linspace(0, len(starts) - 1, AUTO_PITCH_MAX_WINDOWS)
        uniq = sorted(set(int(round(i)) for i in idx))
        starts = [starts[i] for i in uniq]
    return starts or [0]


def collect_song_frames(y, sr, nfft=4096, max_frames=240):
    """全曲收集浊音帧，均匀铺满整首歌。"""
    f0s = F0_SEARCH_MIN * np.exp(np.linspace(0, np.log(F0_SEARCH_MAX / F0_SEARCH_MIN), 420))
    cands, confs, specs, wids = [], [], [], []
    n = len(y)
    starts = _window_starts(n, sr)
    win = int(AUTO_PITCH_WINDOW_SEC * sr)
    per_win = max(4, int(max_frames // max(1, len(starts))))
    for wi, s in enumerate(starts):
        seg_all = y[s:s + win] if win > 0 else y
        if len(seg_all) < int(AUTO_PITCH_MIN_SEC * sr):
            continue
        total = max(1, (len(seg_all) - nfft) // nfft + 1)
        step = max(1, int(np.ceil(total / float(per_win))))
        got = 0
        for st in range(0, max(1, len(seg_all) - nfft + 1), step * nfft):
            seg = seg_all[st:st + nfft]
            if len(seg) < nfft:
                break
            if float(np.sqrt(np.mean(seg * seg))) < SILENT_RMS:
                continue
            mag = np.abs(np.fft.rfft(seg * np.hanning(nfft)))
            mmax = float(mag.max())
            if mmax <= 1e-12:
                continue
            prom, binhz = _prom_from_mag(mag, sr, nfft)
            best_f, best_v = None, -99.0
            for f in f0s:                      # 逐帧只取最佳候选，不做八度校正
                v = _hfit(prom, binhz, f)
                if v is not None and v > best_v:
                    best_v, best_f = v, float(f)
            if best_f is None or best_v < 1.0:
                continue
            cands.append(best_f)
            confs.append(max(0.0, min(1.0, (best_v + 8.0) / 20.0)))
            specs.append(mag / mmax)           # 归一化：每帧等权，响的帧不主导
            wids.append(wi)
            got += 1
            if got >= per_win:
                break
    if len(cands) < 3:
        return None, None, None, None, 0
    return (np.asarray(cands, dtype=np.float64),
            np.asarray(confs, dtype=np.float64),
            np.asarray(specs, dtype=np.float64),
            np.asarray(wids, dtype=np.int64),
            len(cands))


def robust_song_f0(cands, confs, wids):
    """整首歌的主音区基频 = 帧级加权众数（抗成段离群）。"""
    c = np.asarray(cands, dtype=np.float64)
    w = np.asarray(confs, dtype=np.float64)
    lf = np.log2(np.clip(c, 1e-6, None))
    bw = float(MODE_BW_SEMI) / 12.0

    # ① 在对数频率轴上扫密度峰（按置信加权）
    grid = np.arange(lf.min() - bw, lf.max() + bw, max(1e-4, bw / 4.0))
    if len(grid) == 0:
        return float(np.median(c)), np.ones_like(c, dtype=bool), 1.0
    dens = np.array([float(w[np.abs(lf - g) <= bw / 2.0].sum()) for g in grid])
    k = int(np.argmax(dens))
    pk = float(grid[k])
    # 峰值密度占比：主音区占了全曲多大权重（比"选中多少帧"更能反映是否真有主音区）
    share = float(dens[k]) / (float(w.sum()) or 1.0)

    # ② 峰附近收窄再取中位：比直接用 bin 中心稳
    tol = float(MODE_REFINE_SEMI) / 12.0
    sel = np.abs(lf - pk) <= tol
    if int(sel.sum()) < 3:
        sel = np.ones_like(c, dtype=bool)
    f0 = float(np.median(c[sel]))

    try:
        logging.info("AUTO PITCH: 全曲中位=%.1fHz 主音区众数=%.1fHz (峰%.1fHz, "
                     "峰值占比%.0f%%)", float(np.median(c)), f0, 2.0 ** pk, share * 100.0)
    except Exception:
        pass
    return f0, sel, share


def _global_octave_decide(c, prom, gmag, binhz):
    """在全局平均谱上一次性决定真基频，避免逐帧翻转。"""
    pushed_up = False
    if OCT_PUSH_ENABLE:
        for _ in range(max(0, OCT_PUSH_MAX)):
            r = _oe_ratio(gmag, binhz, c)
            if r is not None and r < MIX_OE_RATIO and c * 2.0 <= F0_SEARCH_MAX:
                c *= 2.0
                pushed_up = True
            else:
                break
    if pushed_up:
        logging.info("AUTO PITCH: 全局八度上推 %.1fHz -> %.1fHz "
                     "(偶次谐波占优，判为低八度误检；误推请设 RVC_OCT_PUSH=0)",
                     c / 2.0, c)
    if (not pushed_up) and SUB_OCTAVE_ENABLE:
        vc_ = _hfit(prom, binhz, c, K=8)
        for _ in range(2):
            h = c * 0.5
            if h < F0_SEARCH_MIN:
                break
            r = _oe_ratio(gmag, binhz, h)
            vh = _hfit(prom, binhz, h, K=8)
            fr = _fund_ratio(gmag, binhz, h)
            if (r is not None and r >= SUB_OE_RATIO and vh is not None
                    and vc_ is not None and vh >= vc_ - SUB_FIT_TOL_DB
                    and fr is not None and fr >= SUB_FUND_RATIO):
                c = h
                vc_ = vh
            else:
                break
    return min(F0_SEARCH_MAX, max(F0_SEARCH_MIN, c))


def analyze_song_f0(path):
    """整首歌一次性分析基频。返回 (src_f0, 置信, 浊音帧数, span)。

    span = (p10, p50, p90)：全曲浊音帧的带权分位数，已按全局八度判定的结果整体缩放。
    用于副歌保护：抬调后 p90 不超出模型音域上沿。
    """
    try:
        y, sr = _read_mono_16k(path, max_sec=AUTO_PITCH_SCAN_SEC)
        if y is None:
            logging.info("AUTO PITCH: 无法读取音频，不动调")
            return None, 0.0, 0, None
        sr = sr or 16000
        cands, confs, specs, wids, nf = collect_song_frames(y, sr)
        if cands is None:
            logging.info("AUTO PITCH: 全曲未找到足够浊音帧，不动调")
            return None, 0.0, 0, None

        # ① 主音区 = 帧级加权众数（抗成段离群，不再用全曲中位数）
        m_raw, msel, cover = robust_song_f0(cands, confs, wids)

        # ② 全局平均谱只叠加【主音区内】的帧：八度判据更干净
        if msel is None or int(np.count_nonzero(msel)) < 3:
            msel = np.ones(len(cands), dtype=bool)
        conf = float(np.mean(np.asarray(confs)[msel])) * min(1.0, cover / MODE_SHARE_FULL)
        gmag = np.asarray(specs)[msel].mean(axis=0)
        prom, binhz = _prom_from_mag(gmag, sr, 4096)

        # ③ 一次性决定八度
        m = _global_octave_decide(m_raw, prom, gmag, binhz)

        # ④ 全曲音高分位（用于副歌保护）：按同样的八度结论整体缩放
        span = None
        try:
            c = np.asarray(cands, dtype=np.float64)
            w = np.asarray(confs, dtype=np.float64)
            ratio = (float(m) / float(m_raw)) if (m_raw and m_raw > 0) else 1.0
            c = c * ratio
            # 剔除明显误检的帧，避免个别野值把 p90 拉飞
            keep = (c >= max(F0_SEARCH_MIN, m * 0.5)) & \
                   (c <= min(F0_SEARCH_MAX * 4.0, m * 4.0))
            if int(np.count_nonzero(keep)) >= 3:
                c, w = c[keep], w[keep]
            span = (_wpercentile(c, w, 0.10),
                    _wpercentile(c, w, 0.50),
                    _wpercentile(c, w, 0.90))
            logging.info("AUTO PITCH: 全曲音高分位 p10=%.0f p50=%.0f p90=%.0f Hz",
                         span[0], span[1], span[2])
        except Exception as e:
            logging.warning("AUTO PITCH: 音高分位计算失败(忽略): %s", e)

        logging.info("AUTO PITCH: 全曲浊音帧=%d 主音区=%.1fHz(峰值占比%.0f%%) -> "
                     "全局基频=%.1fHz (置信%.2f)", nf, m_raw, cover * 100.0, m, conf)
        return m, conf, nf, span
    except Exception as e:
        logging.warning("AUTO PITCH: f0 分析异常(不动调): %s", e)
        return None, 0.0, 0, None


def classify_gender(f0, prev=None):
    """整首歌一次性判定性别：'male' / 'female'。

    迟滞带：上次判定过且这次落在分界附近，就沿用上次，避免临界反复横跳。
    """
    if prev in ("male", "female"):
        if abs(f0 - GENDER_SPLIT_HZ) <= GENDER_HYST_HZ:
            return prev
    return "male" if f0 < GENDER_SPLIT_HZ else "female"


def _comfort_pos(f, lo, hi):
    """f 在音域内的对数相对位置 0~1"""
    return math.log(f / lo) / math.log(hi / lo)


def comfort_zone(lo, hi, margin=COMFORT_MARGIN):
    """由模型音域 [lo, hi] 推出"舒适区" [c_lo, c_hi]。

    两端各让出 COMFORT_MARGIN × 对数跨度：训练样本在音域两端最稀疏，
    落点应避开边缘。
    """
    lo = float(max(lo, 1e-6))
    hi = float(max(hi, lo * 1.01))
    span = math.log2(hi / lo)
    m = float(min(max(margin, 0.0), 0.45))
    c_lo = lo * (2.0 ** (span * m))
    c_hi = hi * (2.0 ** (-span * m))
    if not (c_lo < c_hi):
        c_lo, c_hi = lo, hi
    return c_lo, c_hi


def _wpercentile(vals, weights, q):
    """带权分位数（q=0.10/0.50/0.90）"""
    v = np.asarray(vals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if v.size == 0:
        return 0.0
    if w.size != v.size or float(w.sum()) <= 0:
        return float(np.percentile(v, q * 100.0))
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w)
    i = int(np.searchsorted(c, q * float(c[-1])))
    return float(v[min(i, v.size - 1)])


def _plan_shift_by_gender(src, lo, hi, gender):
    """旧规则（RVC_RANGE_DECIDE=0 时启用）：女声 0 / 男声 +12。"""
    if gender == "female":
        return int(FEMALE_PITCH_SEMI)
    semi = int(MALE_OCTAVE_SEMI)
    if MALE_LOG_RANGE and src > 0:
        got = float(src) * (2.0 ** (semi / 12.0))
        if got <= hi * MALE_FIT_MUL:
            return int(max(0, min(AUTO_PITCH_MAX_UP, semi)))
        if MALE_OCTAVE_STRICT:
            logging.info("AUTO PITCH: 男声 %.1fHz 抬%d半音后落点 %.0fHz 超出"
                         "音域上沿%.0fHz（RVC_MALE_OCTAVE_STRICT=1 强制保留）",
                         src, semi, got, hi)
            return int(max(0, min(AUTO_PITCH_MAX_UP, semi)))
        center = math.sqrt(max(lo, 1e-6) * max(hi, lo + 1e-6))
        fit = int(round(12.0 * math.log2(max(center, 1e-6) / float(src))))
        fit = int(max(0, min(AUTO_PITCH_MAX_UP, fit)))
        logging.info("AUTO PITCH: 男声 %.1fHz 抬%d半音落点 %.0fHz 会顶到音域"
                     "上沿%.0fHz -> 改为 %+d 半音（主音区落中心 %.0fHz）"
                     "[想强制八度请设 RVC_MALE_OCTAVE_STRICT=1]",
                     src, semi, got, hi, fit, float(src) * (2.0 ** (fit / 12.0)))
        return fit
    return int(max(0, min(AUTO_PITCH_MAX_UP, semi)))


def _coverage(p10, p90, k, c_lo, c_hi):
    """旋律 [p10,p90] 抬 k 半音后，有多大比例(对数尺度)落进舒适区 [c_lo,c_hi]。"""
    if not (p10 > 0 and p90 > p10):
        return 0.0
    a = p10 * (2.0 ** (k / 12.0))
    b = p90 * (2.0 ** (k / 12.0))
    lo_ov = max(a, c_lo)
    hi_ov = min(b, c_hi)
    if hi_ov <= lo_ov or b <= a:
        return 0.0
    return math.log2(hi_ov / lo_ov) / math.log2(b / a)


def _pick_by_coverage(span, c_lo, c_hi, allow_down=False):
    """在整八度候选里挑"旋律落进舒适区比例最高"的那个。

    覆盖率判据能纠正单点八度误测，并兼顾副歌高端是否冲出舒适区。
    """
    if not span:
        return None
    try:
        p10, p50, p90 = [float(x or 0.0) for x in span[:3]]
    except Exception:
        return None
    if not (p90 > 0 and p10 > 0):
        return None
    cands = [0, 12, 24] + ([-12] if allow_down else [])
    best_k, best_s = 0, -1.0
    for k in cands:
        s = _coverage(p10, p90, k, c_lo, c_hi)
        if s > best_s + 1e-9:
            best_k, best_s = k, s
    return best_k, best_s


def plan_shift(src, lo, hi, gender=None, span=None):
    """是否抬八度取决于源音高是否落在模型舒适音域内，性别仅作日志标签。

    决策优先级：整八度落进舒适区 -> 落进硬音域 -> 取舒适区中心。
    副歌保护：抬调后旋律高端 p90 不超出模型硬上沿 hi。
    """
    src = float(src or 0.0)
    if src <= 0 or not (hi > lo > 0):
        return 0
    if not RANGE_DECIDE:
        return _plan_shift_by_gender(src, lo, hi, gender)

    c_lo, c_hi = comfort_zone(lo, hi)

    p90 = 0.0
    if span:
        try:
            p90 = float(span[2] or 0.0)
        except Exception:
            p90 = 0.0

    # ① 已在舒适区 -> 先用覆盖率复核，不再盲信单点
    if c_lo <= src <= c_hi:
        if RANGE_COVER_DECIDE:
            picked = _pick_by_coverage(span, c_lo, c_hi)
            if picked is not None:
                k_cov, cov = picked
                if k_cov != 0:
                    k_top = int(AUTO_PITCH_MAX_UP)
                    if p90 > 0:
                        k_top = int(min(k_top, math.floor(12.0 * math.log2(
                            (hi * RANGE_TOP_SLACK) / p90))))
                    k_cov = int(max(0, min(int(k_cov), max(0, k_top))))
                    logging.info("AUTO PITCH: 源 %.0fHz 虽在舒适区[%.0f,%.0f]，"
                                 "但覆盖率显示抬 %+d 半音后旋律落进舒适区的比例"
                                 "更高(%.0f%%) -> 采用 %+d [典型成因: 源音高被"
                                 "八度上推误测，确认可设 RVC_OCT_PUSH=0]",
                                 src, c_lo, c_hi, k_cov, cov * 100.0, k_cov)
                    return k_cov
                logging.info("AUTO PITCH: 源 %.0fHz 落在舒适区[%.0f,%.0f]内，"
                             "覆盖率复核 %.0f%% 也是不抬最高 -> pitch 0",
                             src, c_lo, c_hi, cov * 100.0)
        else:
            logging.info("AUTO PITCH: 源 %.0fHz 落在舒适区[%.0f,%.0f]内 "
                         "(音域[%.0f,%.0f]) -> pitch 0（不动调）",
                         src, c_lo, c_hi, lo, hi)
        return 0

    # ② 低于舒适区下沿 -> 上抬
    if src < c_lo:
        # 下限：主音区至少抬进硬音域
        k_floor = 0
        if src < lo:
            k_floor = int(max(0, math.ceil(12.0 * math.log2(lo / src))))
        # 上限：副歌(p90)不冲出模型硬上沿
        k_top = int(AUTO_PITCH_MAX_UP)
        if p90 > 0:
            k_top = int(min(k_top, math.floor(12.0 * math.log2(
                (hi * RANGE_TOP_SLACK) / p90))))
        k_top = int(max(0, k_top))

        why = ""
        k = None
        for oct_k in (12, 24):
            v = src * (2.0 ** (oct_k / 12.0))
            if c_lo <= v <= c_hi:
                k, why = oct_k, "整八度，落点进舒适区"
                break
        if k is None:
            for oct_k in (12, 24):
                v = src * (2.0 ** (oct_k / 12.0))
                if lo <= v <= hi:
                    k, why = oct_k, "整八度，落点在音域内"
                    break
        if k is None:
            center = math.sqrt(c_lo * c_hi)
            k = int(round(12.0 * math.log2(center / src)))
            why = "无整八度可用，落点取舒适区中心 %.0fHz" % center

        raw = int(k)
        # 先套副歌上限，再用"至少进音域"的下限兜住——下限优先
        k = int(min(raw, k_top))
        k = int(max(k, k_floor))
        k = int(max(0, min(AUTO_PITCH_MAX_UP, k)))

        extra = ""
        if k_floor > k_top:
            extra = (" [副歌 p90=%.0fHz 抬后仍会超出音域上沿%.0fHz，"
                     "已优先保住主音区；超出部分由 f0 软天花板压缩处理]" % (p90, hi))
        elif k != raw:
            extra = " [为保副歌不溢出，从 %+d 收到 %+d]" % (raw, k)

        logging.info("AUTO PITCH: 源 %.0fHz 低于舒适区下沿%.0f -> 抬 %+d 半音"
                     "（%s；落点 %.0fHz，副歌顶 %.0fHz / 上沿 %.0fHz）%s",
                     src, c_lo, k, why, src * (2.0 ** (k / 12.0)),
                     (p90 * (2.0 ** (k / 12.0))) if p90 > 0 else 0.0, hi, extra)
        return k

    # ③ 高于舒适区上沿 -> 默认不动调
    if not RANGE_ALLOW_DOWN:
        logging.info("AUTO PITCH: 源 %.0fHz 高于舒适区上沿%.0f -> pitch 0"
                     "（不动调：下压会劣化音质；若确认模型唱不动，"
                     "请调大 RVC_MODEL_F0_RANGE 或设 RVC_RANGE_ALLOW_DOWN=1）",
                     src, c_hi)
        return 0
    v = src * 0.5
    if c_lo <= v <= c_hi:
        logging.info("AUTO PITCH: 源 %.0fHz 高于舒适区上沿%.0f -> "
                     "降 -12 半音（整八度，落点 %.0fHz 进舒适区）",
                     src, c_hi, v)
        return int(max(AUTO_PITCH_MAX_DOWN, -12))
    fit = int(math.ceil(12.0 * math.log2((c_hi * 0.98) / src)))
    fit = int(max(AUTO_PITCH_MAX_DOWN, min(0, fit)))
    logging.info("AUTO PITCH: 源 %.0fHz 高于舒适区上沿%.0f，整八度会跌出音域"
                 " -> 降 %+d 半音（落到舒适区上沿 %.0fHz）",
                 src, c_hi, fit, src * (2.0 ** (fit / 12.0)))
    return fit


def plan_pitch_for_song(path, model, force_gender=None, prev_gender=None):
    """整首歌一次性算出 f0_up_key。
    返回 (pitch_or_None, src_f0, gender, lo, hi, conf)。

    pitch 由"源音高 vs 模型舒适音域"决定，gender 只是日志标签。
    """
    lo, hi = MODEL_F0_RANGE.get(model, (DEFAULT_F0_LOW, DEFAULT_F0_HIGH))
    src, conf, nf, span = analyze_song_f0(path)
    if not src or src <= 0 or hi <= lo:
        return None, src, "unknown", lo, hi, conf
    g = (force_gender or "").strip().lower()
    if g not in ("male", "female"):
        g = FORCE_GENDER if FORCE_GENDER in ("male", "female") else "auto"
    if g not in ("male", "female"):
        g = classify_gender(src, prev_gender)
    _F0_SPAN_LAST[0] = span
    return plan_shift(src, lo, hi, gender=g, span=span), src, g, lo, hi, conf


@app.route("/convert", methods=["POST"])
def convert():
    f = request.files.get("audio")
    if not f:
        return jsonify({"ok": False, "error": "no audio"}), 400
    if F0_DUMP:
        try:
            with open("f0_dump.csv", "w", encoding="utf-8") as fh:
                fh.write("seg,t_rel,raw,fixed\n")
            F0_DUMP_SEG[0] = 0
        except Exception:
            pass

    model        = request.form.get("model", DEFAULT_MODEL)
    f0method     = DEFAULT_F0
    _cf          = request.form.get("f0method", None)
    if _cf and _cf != f0method:
        logging.info("force f0=%s (ignore client '%s')", f0method, _cf)
    f0_up_key    = int(request.form.get("pitch", "0"))
    index_rate   = float(request.form.get("index_rate", "0.75"))
    if INDEX_RATE_MAX is not None and index_rate > INDEX_RATE_MAX:
        logging.info("clamp index_rate %.2f -> %.2f", index_rate, INDEX_RATE_MAX)
        index_rate = INDEX_RATE_MAX
    protect      = float(request.form.get("protect", "0.33"))
    resample_sr  = int(request.form.get("resample_sr", "0"))
    rms_mix_rate = float(request.form.get("rms_mix_rate", "0.25"))
    do_separate  = request.form.get("separate", "1") in ("1", "true", "True")

    task_id = uuid.uuid4().hex
    in_path = os.path.join(OUT_DIR, task_id + ".wav")
    f.save(in_path)

    # 自动变调：这里只解析开关，判定在 run_task 分离之后
    _ap = request.form.get("auto_pitch", None)
    auto_pitch_on = AUTO_PITCH_DEFAULT if _ap is None else (_ap in ("1", "true", "True"))
    force_gender  = request.form.get("gender", None)

    # 手动八度：非 None 时 run_task 跳过自动判定
    octave_semi = None
    if OCTAVE_MODE != "auto":
        _fo = request.form.get("octave", None)
        _fs = request.form.get("octave_semi", None)
        oct_n = MANUAL_OCTAVE
        semi_n = MANUAL_OCTAVE_SEMI
        if _fo is not None and _fo.strip() != "":
            try:
                oct_n = int(float(_fo))
            except Exception:
                pass
        if _fs is not None and _fs.strip() != "":
            try:
                semi_n = int(float(_fs))
            except Exception:
                pass
        octave_semi = int(oct_n) * OCTAVE_STEP + int(semi_n)
        if auto_pitch_on:
            logging.info("OCTAVE: 手动模式(RVC_OCTAVE_MODE=%s)，"
                         "忽略客户端 auto_pitch=1，抬 %d 档 x %d 半音 = %+d 半音",
                         OCTAVE_MODE, int(oct_n), int(OCTAVE_STEP), int(octave_semi))

    with _tasks_lock:
        _tasks[task_id] = {"status": "running", "progress": 0, "stage": "queued",
                           "result": None, "vocal": None, "instrumental": None,
                           "error": None, "created_at": time.time()}

    with _infer_lock:
        if _loaded_model[0] != model:
            try:
                free_gpu()
                vc.get_vc(model)
                _loaded_model[0] = model
                install_f0_guard()          # 必须在 get_vc 之后：它 patch vc.get_f0
                logging.info("model %s loaded", model)
            except Exception as e:
                with _tasks_lock:
                    _tasks[task_id]["status"] = "error"
                    _tasks[task_id]["error"] = "init vc failed: " + str(e)
                return jsonify({"ok": True, "task_id": task_id, "status": "error"})

    t = threading.Thread(target=run_task, args=(
        task_id, in_path, model, f0method, f0_up_key, find_index(model),
        index_rate, protect, resample_sr, rms_mix_rate, do_separate,
        auto_pitch_on, force_gender, octave_semi), daemon=True)
    t.start()
    return jsonify({"ok": True, "task_id": task_id, "status": "running",
                    "separate": do_separate})


@app.route("/status/<task_id>", methods=["GET"])
def status(task_id):
    with _tasks_lock:
        task = _tasks.get(task_id)
        if not task:
            return jsonify({"ok": False, "error": "task not found"}), 404
        resp = {"ok": True, "status": task["status"],
                "stage": task.get("stage", ""),
                "progress": task.get("progress", 0)}
        if task["status"] == "done":
            resp["file"] = task["result"]
            if task.get("vocal"):
                resp["vocal"] = task["vocal"]
            if task.get("instrumental"):
                resp["instrumental"] = task["instrumental"]
        elif task["status"] == "error":
            resp["error"] = task["error"]
    return jsonify(resp)


@app.route("/result/<name>", methods=["GET"])
def result(name):
    p = os.path.join(OUT_DIR, name)
    if not os.path.exists(p):
        return jsonify({"ok": False}), 404
    return send_file(p, mimetype="audio/wav")


@app.route("/cleanup", methods=["GET", "POST"])
def cleanup_api():
    """手动触发清理。
      GET  /cleanup         按规则清理过期文件
      GET  /cleanup?force=1 强制清理（连受保护的近期成品也删，谨慎）
    返回清理掉的条目数与释放的字节数。
    """
    force = request.args.get("force", "") in ("1", "true", "True")
    r = cleanup_out_dir(force=force)
    dropped = gc_task_table()
    return jsonify({"ok": True, "removed": r.get("removed", 0),
                    "freed_mb": round(r.get("freed", 0) / 1048576.0, 2),
                    "dropped_tasks": dropped, "force": force,
                    "dir_mb": round(_dir_size_bytes(OUT_DIR) / 1048576.0, 2)})


@app.route("/storage", methods=["GET"])
def storage_api():
    """查看 bridge_out 当前占用与清理配置，方便确认清理是否生效"""
    return jsonify({
        "ok": True,
        "dir_mb": round(_dir_size_bytes(OUT_DIR) / 1048576.0, 2),
        "max_total_mb": CLEANUP_MAX_TOTAL_MB,
        "enabled": CLEANUP_ENABLED,
        "interval_sec": CLEANUP_INTERVAL_SEC,
        "keep_after_done_sec": CLEANUP_KEEP_AFTER_DONE_SEC,
        "max_age_sec": CLEANUP_MAX_AGE_SEC,
        "tmp_age_sec": CLEANUP_TMP_AGE_SEC,
        "dbg_age_sec": CLEANUP_DBG_AGE_SEC,
        "tasks_in_memory": len(_tasks),
        "active_ids": len(_active_ids),
    })


if __name__ == "__main__":
    logging.info("RUNTIME_PYTHON = %s", RUNTIME_PYTHON)
    logging.info("SEGMENT_SEC = %d (0 = whole-pass, same as webui)", SEGMENT_SEC)
    if OCTAVE_MODE == "auto":
        logging.info("OCTAVE = auto（走舒适音域/性别自动判定）")
    else:
        logging.info("OCTAVE = manual：抬 %d 档 x %d 半音/档 %+d 微调"
                     " -> 每首歌固定 pitch %+d（不跑自动判定）。"
                     "改法：set RVC_OCTAVE=1 后重启服务（1=男声源抬调，0=女声源不抬）；"
                     "档位宽度用 RVC_OCTAVE_STEP 调（当前 %d 半音）",
                     MANUAL_OCTAVE, OCTAVE_STEP, MANUAL_OCTAVE_SEMI,
                     MANUAL_OCTAVE * OCTAVE_STEP + MANUAL_OCTAVE_SEMI, OCTAVE_STEP)

    # 启动后台清理线程
    start_cleanup_thread()
    if CLEANUP_ON_START and CLEANUP_ENABLED:
        try:
            r = cleanup_out_dir()
            logging.info("cleanup on start: removed %d items, freed %.1f MB",
                         r.get("removed", 0), r.get("freed", 0) / 1048576.0)
        except Exception:
            logging.exception("cleanup on start failed")

    try:
        vc.get_vc(DEFAULT_MODEL)
        _loaded_model[0] = DEFAULT_MODEL
        install_f0_guard()          # 启动时也装上，预加载路径同样走守卫
        free_gpu()
        logging.info("model %s preloaded, ready.", DEFAULT_MODEL)
    except Exception as e:
        logging.warning("preload failed: %s", e)
    if os.environ.get("RVC_OPEN_BROWSER", "0") in ("1", "true", "True"):
        import threading, webbrowser
        def _open_web_ui():
            time.sleep(45)
            try:
                webbrowser.open("http://127.0.0.1:5050/")
            except Exception:
                pass
        threading.Thread(target=_open_web_ui, daemon=True).start()
        logging.info("web UI will open in browser after 45s")
    app.run(host="127.0.0.1", port=5050, threaded=True)
