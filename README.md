# pairwise-audio-gapless-queue

## 领域

应用开发 / 游戏、图形与多媒体（音乐播放器）

## 主题

无损切歌、缓冲就绪门控、队列版本预载与音频时钟校准。

## 故障与修复对应

题目描述的六个根因，在 `cross/gapless.py` 中各有一个真实状态机/算法原语和
一份 `fn(1)` 确定性证据报告：

| # | 故障现象 | 修复策略 | 入口 / 核心类 |
|---|---------|---------|--------------|
| 1 | 切歌按当前曲目进度触发，缓冲未就绪就起播，蓝牙耳机先出半秒上一首尾音 | 切歌必须**缓冲就绪**（首帧到达且缓冲达到水位），进度阈值只负责“武装” | `gpl_buffer_ready` / `BufferReadyGate` / `switch_decision` |
| 2 | 无缝播放靠解码器预载，队列被用户重排后预载的还是旧下一首 | 预载槽携带**队列版本号**，重排即 `version+1`，版本/目标不匹配立即作废并按新 next 刷新 | `gpl_preload_version` / `QueueModel` / `VersionedPreloader` |
| 3 | 进度按墙钟累加，音频设备重开后时钟回跳、进度条来回抖 | 进度以**音频设备实际消耗帧**为权威；设备重开用重开前媒体位置重建连续性锚点 | `gpl_clock_align` / `AudioClock` / `ProgressBar` |
| 4 | 均衡器设置被杀进程后没落盘，重启回到默认 | 每次变更都临时文件 + `fsync` + `os.replace` **原子即存**，新实例同路径加载即恢复 | `gpl_setting_persist` / `SettingStore` |
| 5 | 播放列表按文件路径去重，同一首歌放两个目录被当成两首、随机重复 | **音频指纹**（帧级对数能带量化指纹）先按指纹 id 精确聚簇，再按相似度合并转码副本；无指纹回退路径键 | `gpl_fingerprint_dedup` / `audio_fingerprint` / `dedup_tracks` |
| 6 | 随机播放没有已播集合，同一首可能重复出现 | **已播集合**洗牌袋：每轮不放回抽取、轮内每曲恰好一次，耗尽才开新轮并避免跨轮连续重复 | `gpl_shuffle_history` / `PlayedSetShuffler` |

另有九个管线入口把六个子系统串成可审计、可渲染、可重放的端到端流程：
`load_gapless`、`build_gapless`、`render_gapless`、`validate_gapless`、
`metrics_gapless`、`audit_gapless`、`fallback_gapless`、
`determinism_gapless`、`replay_gapless`。

## 目录

- `cross/__init__.py`
- `cross/gapless.py`：全部实现（仅 Python 标准库，无第三方依赖）
- `tests/test_gapless.py`：平台自带的 15 个契约用例（`fn(1)` 返回非 None）
- `tests/test_gapless_behavior.py`：六项修复的 56 个行为/不变量用例
- `smoke_gapless.py`：根目录六项修复自检脚本（50 条不变量 + 15 入口契约）
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
# 完整测试（15 契约 + 56 行为，共 71 passed）
python3 -m pytest -q

# 六项修复 + 15 入口的可读自检（退出码 0 即全部通过）
python3 smoke_gapless.py

# 模块自带自检（等价断言 + ALL_OK）
python3 cross/gapless.py

# 可选规模基准（洗牌/队列移动/指纹计时）
python3 smoke_gapless.py --bench
```

## 约定

- 所有 15 个入口都允许 `fn(1)` 种子调用并返回可 JSON 序列化的证据字典
  （`ok: True` + `checks` + 数值 `headline`）；非法输入返回 `ok: False`
  与结构化错误，不在种子路径抛异常。
- `1` 被解释为确定性种子；dict 为配置/夹具；list 为样本序列或曲目列表。
- 所有数值夹具固定（如 90% 进度块 540/600、BT 环 24000 样本=500ms、
  就绪水位 12000 样本=250ms、指纹转码相似度 ≈0.78 而异曲 ≤0.19），
  因此结果可逐次复现；`determinism_gapless` 与 `replay_gapless` 对
  两次运行/脚本重放的轨迹做了一致性校验。

初始状态：`cross/gapless.py` 中 15 个入口全部抛出 `NotImplementedError`，
15 个契约用例全部失败；修复后 `pytest -q` 为 `71 passed`，
`smoke_gapless.py` 输出 `ALL PASS —— 六项修复不变量与 15 个入口全部通过`。
