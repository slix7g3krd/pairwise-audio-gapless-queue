#!/usr/bin/env python3
"""pairwise-audio-gapless-queue 六项修复行为自检。

用法：
    python3 smoke_gapless.py          # 15 个入口契约 + 六组不变量（约 2 秒）
    python3 smoke_gapless.py --bench  # 额外跑队列/洗牌/指纹规模基准

退出码 0 表示全部通过，非 0 表示有不变量失败。平台生成的验证脚本会直接运行
本文件与 ``python3 -m pytest -q``。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cross.gapless as mod  # noqa: E402

ENTRIES = [
    "gpl_buffer_ready",
    "gpl_preload_version",
    "gpl_clock_align",
    "gpl_setting_persist",
    "gpl_fingerprint_dedup",
    "gpl_shuffle_history",
    "load_gapless",
    "build_gapless",
    "render_gapless",
    "validate_gapless",
    "metrics_gapless",
    "audit_gapless",
    "fallback_gapless",
    "determinism_gapless",
    "replay_gapless",
]

SCENARIOS = [
    ("1. 切歌按缓冲就绪", mod.demo_buffer_ready,
     lambda h: f"旧策略 {h['legacy_switch_block']} 块(90%)即切、尾音 "
               f"{h['legacy_tail_bleed_ms']}ms；修复后 {h['fixed_switch_block']} 块边界"
               f"且缓冲水位 {h['ready_threshold_ms']}ms 就绪，等待 {h['fixed_waited_ms']}ms，"
               f"尾音 {h['fixed_tail_bleed_samples']} 样本"),
    ("2. 预载按队列版本刷新", mod.demo_preload_version,
     lambda h: f"v1 预载 {h['v1_preload_target']}；重排后 next={h['next_after_reorder']}，"
               f"旧预载仍给 {h['legacy_served_after_reorder']}（故障）；修复刷新为 "
               f"{h['v2_preload_target']}，作废旧槽 {h['stale_preloads_discarded']} 个"),
    ("3. 进度按音频时钟校准", mod.demo_clock_align,
     lambda h: f"修复时钟重开跳变 {h['fixed_jump_at_reopen_samples']} 样本、回退 "
               f"{h['fixed_backtrack_count']} 次、终位 {h['fixed_final_position']}；"
               f"墙钟旧实现回退 {h['legacy_backtrack_count']} 次、最大回跳 "
               f"{h['legacy_max_backtrack_samples']} 样本({h['legacy_max_backtrack_ms']}ms)"),
    ("4. 设置按变更即存", mod.demo_setting_persist,
     lambda h: f"每次变更原子落盘（{h['persist_calls']} 次写）；杀进程重启恢复 bass="
               f"{h['restored_bass_db']}dB/treble={h['restored_treble_db']}dB；"
               f"旧实现被杀后 bass 回到 {h['legacy_bass_after_kill_db']}dB；"
               f"tmp 残留 {h['tmp_files_left']}；坏文件恢复={h['corrupt_recovered']}"),
    ("5. 曲目按音频指纹去重", mod.demo_fingerprint_dedup,
     lambda h: f"曲库 {h['library_size']} 条；路径去重剩 {h['path_dedup_unique']}（漏判）；"
               f"指纹去重剩 {h['fingerprint_unique']}，移除 {h['duplicates_removed']}"
               f"（精确副本 {h['exact_duplicates_removed']} + 转码合并 "
               f"{h['near_duplicates_merged']}）；转码相似度 {h['reencode_similarity']}，"
               f"异曲相似度 {h['song_b_similarity']}/{h['song_c_similarity']}"),
    ("6. 随机按已播集合", mod.demo_shuffle_history,
     lambda h: f"{h['track_count']} 首抽 {h['draws']} 次：轮内重复 "
               f"{h['within_round_repeats']}、相邻重复 {h['consecutive_repeats']}、"
               f"换轮 {h['cycle_resets']} 次；首轮 {h['first_round_order']}；"
               f"无记忆旧随机 24 抽重复 {h['naive_repeat_draws_in_24']} 次；"
               f"种子确定性={h['deterministic']}"),
]


def run_bench() -> int:
    print()
    print("=" * 72)
    print("规模基准（--bench）")
    print("=" * 72)
    failures = 0

    t0 = time.perf_counter()
    keys = [f"track-{i}" for i in range(200)]
    sh = mod.PlayedSetShuffler(keys, seed=20261202)
    sh.draw_many(2000)
    rounds = sh.round_orders()
    repeats = sum(len(v) - len(set(v)) for v in rounds.values())
    dt = (time.perf_counter() - t0) * 1000
    ok = repeats == 0 and sh.cycle_resets >= 9
    print(f"[{'PASS' if ok else 'FAIL'}] 200 曲洗牌 2000 抽：{dt:.1f}ms，"
          f"轮内重复={repeats}，换轮={sh.cycle_resets}")
    failures += 0 if ok else 1

    t0 = time.perf_counter()
    q = mod.QueueModel([f"q{i}" for i in range(500)])
    for i in range(1000):
        q.move(f"q{i % 500}", (i * 37) % 500)
    versions_ok = q.version == 1001 and len(q.mutations) == 1000
    dt = (time.perf_counter() - t0) * 1000
    print(f"[{'PASS' if versions_ok else 'FAIL'}] 500 队列 1000 次移动：{dt:.1f}ms，"
          f"version={q.version}（单调）")
    failures += 0 if versions_ok else 1

    t0 = time.perf_counter()
    song = mod.synthesize_song(777, duration_s=2.0)
    fp = mod.audio_fingerprint(song)
    fp2 = mod.audio_fingerprint([0.98 * x for x in song])
    sim = mod.fingerprint_similarity(fp, fp2)
    dt = (time.perf_counter() - t0) * 1000
    ok = sim["score"] >= mod.FUZZY_THRESHOLD
    print(f"[{'PASS' if ok else 'FAIL'}] 2s 音频指纹+增益副本：{dt:.1f}ms，"
          f"相似度={sim['score']}（阈值 {mod.FUZZY_THRESHOLD}），id={fp['id']}")
    failures += 0 if ok else 1

    return failures


def main() -> int:
    failures = 0
    print("=" * 72)
    print("入口契约：15 个 fn(1) 必须返回 ok=True 的 dict")
    print("=" * 72)
    for name in ENTRIES:
        t0 = time.perf_counter()
        try:
            result = getattr(mod, name)(1)
            ok = isinstance(result, dict) and result.get("ok") is True
            detail = "" if ok else str(result)[:400]
        except Exception as exc:  # noqa: BLE001
            ok = False
            detail = f"{type(exc).__name__}: {exc}"
        dt = (time.perf_counter() - t0) * 1000
        print(f"[{'PASS' if ok else 'FAIL'}] {name:26s} {dt:8.1f}ms")
        if not ok:
            failures += 1
            print("       ->", detail)

    print()
    print("=" * 72)
    print("六项修复的关键不变量")
    print("=" * 72)
    for title, fn, evidence in SCENARIOS:
        try:
            report = fn({})
            checks = report.get("checks", {})
            bad = [key for key, value in checks.items() if not value]
            ok = report.get("ok") is True and not bad
            print(f"[{'PASS' if ok else 'FAIL'}] {title}  "
                  f"({len(checks) - len(bad)}/{len(checks)} 不变量)")
            for key in bad:
                print(f"        ✗ {key} = {checks[key]!r}")
                failures += 1
            try:
                print(f"        {evidence(report.get('headline', {}))}")
            except Exception as exc:  # noqa: BLE001
                print(f"        (证据行生成失败: {exc})")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[FAIL] {title}  场景抛异常: {type(exc).__name__}: {exc}")

    if "--bench" in sys.argv:
        failures += run_bench()

    print()
    if failures == 0:
        print("ALL PASS —— 六项修复不变量与 15 个入口全部通过")
        return 0
    print(f"{failures} 项失败")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
