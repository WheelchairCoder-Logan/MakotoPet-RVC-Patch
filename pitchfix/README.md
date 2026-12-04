# pitchfix — 翻唱音高自动校准

把 RVC 翻唱里**唱错的音**自动找出来并修准，不需要人工标注问题段。

输入原唱 + 翻唱人声，输出校准后的翻唱人声和一份决策报告。

```bash
# 最简：给整曲原唱，程序自己分离人声
python pitchfix.py --song 原曲.wav --cover 翻唱人声.wav --out fixed.wav --lang ja

# 推荐：已有分离好的原唱人声（快，且适合放进现有流水线）
python pitchfix.py --orig-vocal 原唱人声.wav --cover 翻唱人声.wav --out fixed.wav
```

---

## 一、为什么这样设计（都是踩过的坑）

这套流程不是从论文抄的，是反复实测收敛出来的。四条原则对应四个真实故障：

| 原则 | 对应故障 |
|---|---|
| **只改有证据的错音，其余样本逐位保留** | PSOLA 会按目标曲线重新合成整轨。早期版本整轨重合成，把 RMVPE 把 466Hz 误读成 367Hz 的地方"重新唱错"，一首歌里三个本来正确的音被改坏。现在只对需要变调的区间做局部重合成。 |
| **判据用音符，不用逐帧 F0** | 逐帧 F0 会被亚谐波、八度跳变污染；RMVPE 在女声高音常把 2 次谐波当基频，或反过来读成低八度。音符级转录（GAME）在音乐上自洽，还自带边界和时长。 |
| **用原唱频谱做二次仲裁** | GAME 在长音和双声部段会抓错声部（实测：3 秒长音判成高八度，而频谱里基频占绝对主导）。用两侧谐波总支撑比较，才能判断"到底谁是对的"。 |
| **证据不足就不改** | 改坏一个正确音符的代价远大于漏掉一个错音。全曲 548 个判定里通常只有 5% 会被修。 |

另外两次失败的路线，记录在此避免重走：

- **源头注入**（把音符 F0 喂给 RVC 转换）：RVC 的 content 特征会把注入音高拉偏约 1.5 个半音，高音区不可靠。
- **多源投票**（2 条分离轨 × RMVPE/PYIN）：4 个提取器在争议点互相矛盾，无法收敛。

---

## 二、流程

```
原曲 ──BS-RoFormer──> 原唱人声 ──GAME──> 音符序列(音高+边界)
                                          │
翻唱人声 ──RMVPE──> 连续 F0 ──────────────┤
                                          ▼
                              音符级仲裁（频谱谐波支撑）
                                          │
                                          ▼
                          抖动平滑（仅限已判定要修的音符内）
                                          │
                                          ▼
                     局部 PSOLA（只改该改的块，其余逐位保留）
```

五个阶段：

1. **原唱人声**：`--song` 时自动调 BS-RoFormer 368（SDR 12.96）分离；`--orig-vocal` 时直接用。
2. **音符提取**：GAME（openvpi）官方 ONNX，输出音符级 MIDI（浮点音高 + 边界 + 时长），不是逐帧曲线。
3. **翻唱 F0**：RMVPE 提连续 F0，用来算"这个音符翻唱唱成了什么"。
4. **仲裁**：对每个音符比较——GAME 说该唱 A，翻唱唱了 B，谁的音高在原唱频谱里谐波支撑更强？
5. **局部修正**：只对判定要修的音符做 TD-PSOLA（保留 formant 与颤音），块内两侧 12ms 交叉淡化。

---

## 三、参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--cover` | 必填 | 翻唱人声（建议用分离后的干声，不要带伴奏） |
| `--song` / `--orig-vocal` | 二选一 | 整曲原唱（自动分离）/ 已分离原唱人声 |
| `--out` | 必填 | 输出 wav |
| `--report` | 无 | 决策报告 json |
| `--lang` | `ja` | GAME 语言：`ja` `zh` `en` `yue` |
| `--protect` | 空 | 保护区间，永不修改。如 `199.03-199.66,132.8-133.4` |
| `--notes-cache` | 无 | 复用已提取音符 json（GAME 采样有随机性，固定它结果可复现） |
| `--save-notes` | 关 | 把音符写进报告，下次可直接当 cache 用 |
| `--pitch-tol` | 60 | 偏差超过该音分才算走音 |
| `--max-shift` | 700 | 单音符最大修正音分，超过视为判据可疑，不改 |
| `--min-support` | 0.55 | GAME 侧谐波最低支撑，低于则判为 GAME 抓错 |
| `--support-ratio` | 0.85 | 翻唱侧支撑 / GAME 侧支撑 超过此值 → 两者都成立（双声部或本就唱对），不改 |
| `--cover-peak` | 0.45 | 翻唱基频峰过强则不改（翻唱确实在唱这个音） |
| `--dezip-tol` | 150 | 音符内部的短时跳变阈值（音分），用于压电音 |
| `--dry-run` | 关 | 只出报告不动音频 |

调参建议：**先跑 `--dry-run` 看报告**。若 `skipped_summary` 里 `both-valid` 偏多而你确信该改，把 `--support-ratio` 提到 `0.95`；若改出了不该改的地方，把它加进 `--protect`。

### 性能与资源

GAME 的 ONNX 推理走 CPU（onnxruntime 只有 CPU provider）。为了不抢前台应用：

| 机制 | 默认 | 说明 |
|---|---|---|
| 线程数 | **自动** | `核数 // 3`，上限 8；当前负载 >55% 时减半。可用 `PITCHFIX_THREADS` 固定 |
| 进程优先级 | Below Normal | worker 启动即降级，前台程序优先 |
| 提取遍数 | 1 | `--passes 2` 更稳（合并去随机性），但耗时翻倍 |
| 静音裁剪 | 关闭 | `--trim-silence` 可省约 13% 时间；会略微改变块时长，只在对速度极敏感时开 |
| 音符缓存 | 开启 | 同一首原曲只算一次，之后 15-20 秒 |

实测（5:03 歌曲，24 核）：首次单遍约 2.5-3 分钟，缓存后约 18 秒。

**为什么不做“先粗筛再决定是否跑 GAME”**：RVC 输出的音高本来就跟着原唱 F0 走，
两者偏差天然很小；用“偏差大不大”当跳过条件，会把真正需要修的段（原唱 F0 本身读错、
翻唱照抄）误判成正常。代价是偶尔多跑一次，但不会漏修。

时间都花在 GAME 上（单遍约 95%），其余环节可忽略：整曲 RMVPE 约 15s、
仲裁 0.5s、PSOLA 1.3s。报告里的 `timing` 字段就是这几个数。

---

## 四、报告

```json
{
  "notes": 575,
  "decided": 548,
  "fixed": [{"t0": 110.40, "t1": 110.66, "from": 517.0, "to": 393.0, "cents": -474,
             "supp_g": 1.02, "supp_c": 0.31, "conf": 0.71}],
  "skipped_summary": {"in-tune": 458, "both-valid": 21, "unvoiced": 18,
                      "cover-peak-strong": 12, "game-unsupported": 7, "protected": 4},
  "dezip_segments": 10,
  "psola_blocks": 23,
  "changed_frames_pct": 2.90
}
```

`skipped_summary` 的键含义：

- `in-tune`：本来就准（绝大多数）
- `both-valid`：GAME 音高和翻唱音高在原唱频谱里都有支撑 → 双声部，或翻唱其实唱对了
- `unvoiced`：这个音符区间翻唱没声音（换气/停顿）
- `cover-peak-strong`：翻唱基频峰很强，说明它确实在唱那个音
- `game-unsupported`：GAME 的音高在原唱频谱里找不到支撑 → GAME 自己错
- `protected`：命中 `--protect`

`conf` = `supp_g - supp_c`，越大越可信。`conf < 0.25` 的建议人工听一下。

---

## 五、实测效果（CryForMe，5:03）

| 指标 | 校准前 | 校准后 |
|---|---|---|
| 音符 <25 音分 | 70.7% | 74.6% |
| 音符 <50 音分 | 84.7% | 88.7% |
| 音符 <100 音分 | 89.8% | 93.3% |
| 变调帧占比 | — | 2.90%（23 块 / 全曲 303s） |

未命中的区间与原始翻唱**逐样本完全一致**（max diff = 0）。

---

## 六、已知边界

1. **"发虚"修不了**。那是 RVC 模型在特定音域的 content 退化，音高对了也还是虚。根治要给模型补该音域的训练素材。
2. **双声部段保守跳过**。原唱同时有主唱和和声时，GAME 可能抓低音声部，仲裁会判 `both-valid` 跳过，不会乱改。
3. **GAME 长音会错**。超过 2 秒的长音偶尔判成高八度；`--min-support` 和频谱仲裁能挡住大部分，但极端情况仍需 `--protect`。
4. **无伴奏干声效果最好**。`--cover` 若带伴奏，RMVPE 会被伴奏干扰。

---

## 七、在流水线里调用

脚本也提供函数式入口，供 `bridge.py` 或桌宠主程序直接调用，不用走命令行：

```python
import sys
sys.path.insert(0, '/path/to/pitchfix')
from pitchfix import calibrate

calibrate(
    cover='bridge_out/xxx_vocal.wav',        # RVC 输出的翻唱干声
    out='bridge_out/xxx_vocal_fixed.wav',
    orig_vocal='cache/原唱人声.wav',          # 已有分离人声时用这个，最快
    # song='原曲.wav',                       # 没有分离人声时用这个，自动分离（+55s/首）
    report='bridge_out/xxx_report.json',
    notes_cache='cache/xxx_notes.json',      # 同曲重复翻唱时复用，结果可复现
    lang='ja',
    protect='',
)
```

`extra` 参数可透传任意命令行开关，例如 `extra=['--pitch-tol', '80']`。

建议的接入位置：RVC 转换出人声之后、与原唱兜底混音之前。只处理人声轨，不碰伴奏。

## 八、依赖

- Python 3.10+，`numpy` `soundfile` `librosa` `onnxruntime` `psola`
- RVC 环境（提供 `infer/rmvpe.py` 与 `assets/rmvpe/rmvpe.pt`），路径自动探测，或 `--rvc-root` 指定
- GAME ONNX 模型（`encoder.onnx` 等 5 个文件），路径自动探测，或 `--game-model` 指定
- `--song` 模式额外需要 BS-RoFormer 权重（`assets/pymss_weights/*roformer*.ckpt`）

模型来源：
- GAME: <https://github.com/openvpi/GAME>（MIT，官方提供 ONNX，small 46MB / medium 180MB / large 362MB）
- BS-RoFormer: UVR5 生态权重
