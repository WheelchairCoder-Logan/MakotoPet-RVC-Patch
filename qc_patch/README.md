# QC 音高补丁系统

翻唱成品的**事后音高修正**关卡：只重合成听感确认有问题的短窗口，其余部分逐样本保持不变。不改动 `bridge.py`，不替换整段原曲。

## 它解决什么

RVC 高音段常因 F0 提取误读（亚谐波 / 跳变）出现音高不稳、金属电音。本系统在翻唱生成后，对指定窗口重新构造可靠 F0，用 RVC 自己的声码器重转换并拼回，只动问题窗口。

修正分三层：

1. **QC 窗口 F0 注入重转换**（一线）：对 `songs.json` 里 `windows` 指定的每个窗口，取目标 F0 → 重转换 → 有声验证 → 通过才采纳。
2. **闭嘴长段营救**（一线）：翻唱失声但原唱有声的长段，同样走 F0 注入重转换，让翻唱自己的声音接管。
3. **原曲补洞兜底**（二线）：一线修复后仍失声的段，用未分离原曲填补（交叉淡化）。

目标 F0 来源（逐窗口配置 `window_src`）：

- `consensus`（默认，推荐）：原唱人声 RMVPE ∩ pyworld 一致帧，声段内中值平滑。**强制只用共识帧，覆盖率再低也不做轮廓搜索**，非共识帧保留 RVC 自带 F0。这是听感确认最稳的判据（鸟之诗 31s / CryForMe 223–231s 均用它修好）。
- `lead_ins`：伴奏轨窄带主唱泄漏峰追踪。**使用前须确认该泄漏不是伴奏里的恒定音**——若全曲 F0 恒定，那是伴奏 pad，不是主唱。
- 不填 + 覆盖 ≥55%：原唱共识；覆盖 <55%：自动 `contour_fill` 全曲搜索时长/轮廓/边界最相似的声段，借用其绝对 F0（适合旋律重复的歌曲）。轮廓搜索对首尾音相同这一约束不敏感，可能拼接不自然；若听感不佳，改用显式 `consensus`。

多个 `windows` 重叠时，后面的窗口覆盖前面的（例如 CryForMe：199–227.5s 用 `lead_ins`，223–231s 用 `consensus` 覆盖其尾部）。

显存守护：禁用 CUDA graph 缓存 + RMVPE 分段推理 + 阶段间释放 + 后台显存/温度监控，防止长时满载触发驱动 TDR / 蓝屏。

## 文件

| 文件 | 作用 |
|---|---|
| `qc_f0patch.py` | 主补丁：F0 注入重转换 + 闭嘴营救 + 原曲兜底 |
| `qc_gpu_guard.py` | 显存守护：`safe_infer` / `release` / `GPUMonitor` |
| `qc_gate.py` | QC 检测关卡：跑调 / 电音 / 闭嘴三类自动报告 |
| `qc_verify.py` | 补丁前后逐秒 F0 与频谱平坦度验证 |
| `songs.json` | 歌曲配置（路径、问题窗口、F0 来源、验证点） |

## 依赖

与主翻唱系统相同：`runtime/python.exe` 环境、`assets/weights/mako.pth`、`assets/rmvpe/rmvpe.pt`、`infer/` 与 `configs/` 模块、`bridge.py` 产出的分轨（flac/wav）。额外需要 `numpy` / `soundfile` / `librosa` / `pyworld`。

脚本放在 RVC 根的 `qc_patch/` 子目录；启动时自动向上定位 RVC 根（靠 `infer/` 或 `bridge.py` 识别），所有产物写入 `qc_out/`。

## 配置 (`songs.json`)

每首歌一个条目，以下划线开头的键是说明、会被忽略：

```json
"my_song": {
  "cover":      "bridge_out/<id>_final.wav",        // 翻唱人声分轨
  "ins":        "bridge_out/<id>_ins.wav",          // 伴奏
  "orig_voc":   "bridge_out/<id>_patch_orig.wav",   // 原唱分离人声
  "raw":        "bridge_out/<id>_input.wav",        // 未分离原曲(兜底用)
  "final":      "qc_out/成品.wav",                  // 输出路径
  "patched_vocal": "qc_out/qc_vocal_<key>.wav",     // 补丁后分轨(verify 用)
  "report":     "qc_out/qc_report_<key>.json",
  "windows":    [[199.0, 227.5], [110.0, 115.5]],  // 听感确认的问题窗口(全曲绝对秒)
  "window_src": {"199.0-227.5": "lead_ins"},        // 逐窗口 F0 来源, 不填走默认
  "verify_tune": [[204.0, 204.5]],                  // verify 的跑调验证点
  "verify_elec": [200.0, 212.0]                     // verify 的电音验证点
}
```

**关键：`windows` 必须是听感确认过的问题窗口。** QC gate 的自动检测有误报，不要直接把它的全部输出当补丁目标——写进去的窗口会被整段重合成。

## 使用流程

在 RVC 根目录执行（`<key>` 为 `songs.json` 中的条目名，省略则取第一个）：

```bat
runtime\python.exe qc_patch\qc_gate.py <key>       :: 1. 自动检测问题段(参考, 有误报)
runtime\python.exe qc_patch\qc_f0patch.py <key>    :: 2. 听感确认后执行补丁
runtime\python.exe qc_patch\qc_verify.py <key>     :: 3. 验证补丁前后的音高/频谱
```

产物在 `qc_out/`：补丁人声分轨、混音成品、F0 目标数组、QC 报告、GPU 监控日志。终端会打印每个窗口的 F0 来源、覆盖率和显存峰值供核对。

## 注意事项

- 补丁只改 `windows` 内的段，窗口外与开源版逐样本一致；改坏别处的常见原因是把误报窗口写了进去。
- `lead_ins` 的 F0 源必须先验证不是恒定伴奏音（见上文），否则会把旋律压成直线。
- 若某窗口补丁后听感反而变差，直接从 `windows` 移除该窗口重跑即可，无需改代码。
