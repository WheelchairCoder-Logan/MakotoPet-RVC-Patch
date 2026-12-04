# -*- coding: utf-8 -*-
import os, sys, json, traceback, types

# 保存真实参数，清空给 config.py 用，import 后恢复
_my_argv = sys.argv
sys.argv = ["separate_worker.py"]

# 以脚本所在目录为根（不依赖调用方的 cwd），保证 assets/ 等相对路径可解析
now_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(now_dir)
os.environ.setdefault("weight_root", "assets/weights")
os.environ.setdefault("weight_pymss_root", "assets/pymss_weights")
os.environ.setdefault("rmvpe_root", "assets/rmvpe")
sys.path.insert(0, now_dir)
sys.modules["webui"] = types.ModuleType("webui")

import argparse
from tools.pymss_webui import pymss_separate

# 恢复原有参数
sys.argv = _my_argv

def find_audio_files(d):
    if not os.path.isdir(d): return []
    return [os.path.join(d,f) for f in os.listdir(d) if f.lower().endswith((".wav",".flac",".mp3",".ogg",".opus",".m4a"))]

def main():
    p = argparse.ArgumentParser(description="PyMSS separator")
    p.add_argument("--input-dir", required=True)
    p.add_argument("--vocal-dir", required=True)
    p.add_argument("--ins-dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--format", required=True)
    p.add_argument("--output-json", required=True)
    a = p.parse_args()
    for d in (a.vocal_dir, a.ins_dir): os.makedirs(d, exist_ok=True)
    r = {"ok": False, "vocals": None, "instrumental": None, "error": None}
    try:
        paths = find_audio_files(a.input_dir)
        if not paths: raise ValueError("no audio in input-dir: " + a.input_dir)
        print("[start] model=%s input=%s" % (a.model, paths[0]), file=sys.stderr); sys.stderr.flush()
        for _ in pymss_separate(a.model, a.input_dir, a.vocal_dir, paths, a.ins_dir, a.format): pass
        vocals = sorted(find_audio_files(a.vocal_dir), key=lambda x: os.path.getmtime(x), reverse=True)
        ins = sorted(find_audio_files(a.ins_dir), key=lambda x: os.path.getmtime(x), reverse=True)
        if not vocals: raise RuntimeError("no vocal produced")
        r["ok"] = True; r["vocals"] = vocals[0]; r["instrumental"] = ins[0] if ins else None
        print("[done] vocal=%s" % os.path.basename(vocals[0]), file=sys.stderr); sys.stderr.flush()
    except Exception as e:
        r["error"] = str(e); traceback.print_exc(file=sys.stderr)
    open(a.output_json, "w", encoding="utf-8").write(json.dumps(r, ensure_ascii=False))
    print(json.dumps(r, ensure_ascii=False))

if __name__ == "__main__":
    main()
