# -*- coding: utf-8 -*-
"""GAME 多遍提取 + 音符集稳定性分析。

目的：GAME 的 D3PM 采样带随机性，同一段原唱两次可能得到不同音符集
（次数 565/573/575/580 都见过），导致同一首歌每次跑出的校准结果不同。
本工具跑 N 遍，落盘每一遍的原始音符，并按两种策略合并：

  union    —— 重叠 >60% 即视为同一音符，音高取支持遍的中位（现有 worker 策略）
  majority —— 仅在 >=ceil(N/2) 遍里都出现的音符才保留（更保守，去掉偶发噪声）

同时给出指定区间的覆盖情况，用来判断"某个关键音符是不是靠运气抽到的"。

用法:
  python tools/notes_passes.py --orig-vocal 原唱人声.wav --passes 3 \
      --out-dir runs/notes_cfm --probe 226.3-228.2 --probe 214.2-215.2
"""
import argparse
import importlib.util
import json
import math
import os
import sys

import numpy as np

DEFAULT_RVC = r"D:/20506/Documents/MakotoPet/release/RVC"


def load_core(rvc_root):
    p = os.path.join(rvc_root, "pitchfix", "pitchfix.py")
    spec = importlib.util.spec_from_file_location("pf_np", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def overlap_ratio(a, b):
    ov = min(a["t1"], b["t1"]) - max(a["t0"], b["t0"])
    return ov / max(1e-6, min(a["t1"] - a["t0"], b["t1"] - b["t0"]))


def cluster(passes, thr=0.6):
    """把 N 遍的音符按时间轴聚成簇：与簇内任一成员重叠 >thr 就归入该簇。"""
    flat = []
    for pi, notes in enumerate(passes):
        for o in notes:
            flat.append((o["t0"], o["t1"], o["hz"], pi))
    flat.sort(key=lambda r: (r[0], -(r[1] - r[0])))
    clusters = []
    for t0, t1, hz, pi in flat:
        cur = {"t0": t0, "t1": t1, "hz": hz}
        hit = None
        for c in clusters:
            if any(overlap_ratio(cur, mem) > thr for mem in c["members"]):
                hit = c
                break
        if hit is None:
            clusters.append({"members": [cur], "pass_ids": {pi}})
        else:
            hit["members"].append(cur)
            hit["pass_ids"].add(pi)
    return clusters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig-vocal", required=True)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--resume", action="store_true",
                    help="复用已生成的 pass*.json，只补跑缺失遍数（中断后继续）")
    ap.add_argument("--probe", action="append", default=[],
                    help="关注区间 a-b，可重复")
    ap.add_argument("--lang", default="ja")
    ap.add_argument("--game-model", default="")
    ap.add_argument("--rvc-root", default=DEFAULT_RVC)
    a = ap.parse_args()

    core = load_core(a.rvc_root)
    gm = a.game_model or core.find_game_model(None)
    os.makedirs(a.out_dir, exist_ok=True)

    g = core.GameExtractor(gm)
    x = core.rd(a.orig_vocal, g.sr)
    # resume: 复用已完成的 pass*.json，只补跑缺失的遍数（卡死/中断后不必重来）
    passes = [None] * max(1, a.passes)
    if a.resume:
        for i in range(len(passes)):
            p = os.path.join(a.out_dir, "pass%d.json" % (i + 1))
            if os.path.isfile(p):
                try:
                    passes[i] = json.load(open(p, encoding="utf8"))
                    print("[resume] pass %d: %d notes" % (i + 1, len(passes[i])), flush=True)
                except Exception:
                    passes[i] = None
    need_extract = any(p is None for p in passes)
    if need_extract:
        g = core.GameExtractor(gm)
    for i in range(len(passes)):
        if passes[i] is not None:
            continue
        notes = g.extract(x, lang=a.lang)
        passes[i] = [{"t0": round(float(o["t0"]), 3),
                      "t1": round(float(o["t1"]), 3),
                      "hz": float(o["hz"])} for o in notes]
        print("[pass %d/%d] %d notes" % (i + 1, a.passes, len(passes[i])), flush=True)
        json.dump(passes[i], open(os.path.join(a.out_dir, "pass%d.json" % (i + 1)),
                                 "w", encoding="utf8"), ensure_ascii=False)

    clusters = cluster(passes)
    need = int(math.ceil(len(passes) / 2.0))

    def emit(cl, keep_all):
        out = []
        for c in cl:
            if not keep_all and len(c["pass_ids"]) < need:
                continue
            t0 = float(np.median([m["t0"] for m in c["members"]]))
            t1 = float(np.median([m["t1"] for m in c["members"]]))
            hz = float(np.median([m["hz"] for m in c["members"]]))
            out.append({"t0": round(t0, 3), "t1": round(t1, 3), "hz": hz,
                        "midi": float(69 + 12 * np.log2(hz / 440.0)),
                        "support": sorted(c["pass_ids"])})
        out.sort(key=lambda o: o["t0"])
        return out

    union = emit(clusters, True)
    majority = emit(clusters, False)
    json.dump(union, open(os.path.join(a.out_dir, "merged_union.json"), "w",
                          encoding="utf8"), ensure_ascii=False)
    json.dump(majority, open(os.path.join(a.out_dir, "merged_majority.json"), "w",
                             encoding="utf8"), ensure_ascii=False)

    print("\n===== 音符集稳定性 =====")
    print("每遍音符数: %s" % ", ".join(str(len(p)) for p in passes))
    print("并集(union)   %d 颗" % len(union))
    print("多数(majority) %d 颗 (需 >=%d 遍支持)" % (len(majority), need))

    # 支持度分布
    sup = {}
    for c in clusters:
        k = len(c["pass_ids"])
        sup[k] = sup.get(k, 0) + 1
    print("簇支持度分布: %s" % ", ".join("%d遍:%d" % (k, sup[k])
                                        for k in sorted(sup)))

    for pr in a.probe:
        s, e = [float(v) for v in pr.split("-")]
        print("\n--- 区间 %.2f-%.2f ---" % (s, e))
        for pi, notes in enumerate(passes):
            hit = [o for o in notes if min(o["t1"], e) - max(o["t0"], s) > 0]
            if hit:
                print("  pass%d: %s" % (pi + 1, " | ".join(
                    "%.2f-%.2f %.0fHz" % (o["t0"], o["t1"], o["hz"]) for o in hit)))
            else:
                print("  pass%d: 无音符" % (pi + 1))
        for name, merged in (("union", union), ("majority", majority)):
            hit = [o for o in merged if min(o["t1"], e) - max(o["t0"], s) > 0]
            print("  %s: %s" % (name, " | ".join(
                "%.2f-%.2f %.0fHz(sup%d)" % (o["t0"], o["t1"], o["hz"],
                                             len(o["support"])) for o in hit) or "无"))


if __name__ == "__main__":
    main()
