# -*- coding: utf-8 -*-
"""bridge 调用金标准闸门链路的包装器。

职责：自动定位 GAME 音符缓存（pitchfix_worker 已生成），调用 tools/goldflow.py，
把审计结果写进 status json 供 bridge 读取。不修改任何音频本身。
"""
import argparse
import glob
import json
import os
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cover", required=True)
    ap.add_argument("--orig-voc", required=True)
    ap.add_argument("--ins", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--notes", default="")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--model", default="mako.pth")
    ap.add_argument("--rvc-root", default="")
    ap.add_argument("--max-change-pct", type=float, default=8.0)
    ap.add_argument("--max-replace-pct", type=float, default=2.0)
    ap.add_argument("--runtime-python", default="")
    a = ap.parse_args()

    root = a.rvc_root or os.path.dirname(os.path.abspath(__file__))
    py = a.runtime_python or os.path.join(root, "runtime", "python.exe")
    notes = a.notes
    if not notes or not os.path.exists(notes):
        cands = glob.glob(os.path.join(a.cache_dir, "notes_*.json"))
        if not cands:
            raise RuntimeError("no GAME notes cache; run pitchfix first or pass --notes")
        notes = max(cands, key=os.path.getmtime)

    audit_path = a.json + ".audit.json"
    cmd = [py, "-I", os.path.join(root, "tools", "goldflow.py"),
           "--cover=" + a.cover, "--orig-voc=" + a.orig_voc,
           "--notes=" + notes, "--ins=" + a.ins, "--raw=" + a.raw,
           "--out=" + a.out, "--json=" + audit_path,
           "--model=" + a.model, "--rvc-root=" + root,
           "--max-change-pct=" + str(a.max_change_pct),
           "--max-replace-pct=" + str(a.max_replace_pct)]
    env = os.environ.copy()
    env["PATH"] = os.path.join(root, "runtime") + os.pathsep + env.get("PATH", "")
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", cwd=root, env=env, timeout=3600)
    if p.returncode != 0:
        raise RuntimeError("goldflow failed: " + (p.stderr or "")[-500:])
    audit = {}
    if os.path.exists(audit_path):
        audit = json.load(open(audit_path, encoding="utf8"))
    status = {
        "ok": bool(audit.get("ok")),
        "gate_pass": bool(audit.get("gate_pass")),
        "changed_pct": audit.get("changed_pct"),
        "replace_pct": audit.get("replace_pct"),
        "inject_applied": audit.get("inject_applied"),
        "inject_rolled_back": audit.get("inject_rolled_back"),
        "replace_segments": audit.get("replace_segments"),
        "notes": os.path.basename(notes),
        "error": audit.get("error"),
    }
    with open(a.json, "w", encoding="utf-8") as f:
        json.dump(status, f, ensure_ascii=False)
    print(json.dumps(status, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
