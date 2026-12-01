"""六项 gapless 修复的行为测试。

仓库自带的 ``tests/test_gapless.py`` 只验证 15 个入口能以 ``fn(1)`` 调用并
返回非 None。这里从题目描述的实际故障出发，验证可观察的数值、状态机性质与
样本/块级不变量，并覆盖可直接复用的真实状态类。
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import cross.gapless as gapless

ROOT = Path(__file__).resolve().parents[1]

ENTRY_NAMES = [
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


@pytest.mark.parametrize("name", ENTRY_NAMES)
def test_seed_entry_returns_jsonable_ok_dict(name):
    result = getattr(gapless, name)(1)
    assert isinstance(result, dict)
    assert result["ok"] is True
    # 评审/审计链路需要直接记录这些证据，所有返回必须可 JSON 序列化。
    json.dumps(result, ensure_ascii=False)


# ----------------------------------------------------------- 1. 缓冲就绪切歌

def test_buffer_seed_report_captures_half_second_tail_contrast():
    report = gapless.demo_buffer_ready(1)
    assert report["ok"] is True
    assert all(report["checks"].values()), report["checks"]

    legacy = report["legacy"]
    fixed = report["fixed"]
    assert legacy["switch_block"] == 540            # 90% × 600 块
    assert legacy["gate_ready_at_switch"] is False
    assert legacy["buffered_at_switch"] == 960      # 仅 20ms
    assert legacy["tail_bleed_samples"] == 24_000  # 蓝牙耳机环 500ms
    assert legacy["tail_bleed_ms"] == pytest.approx(500.0)
    assert legacy["premature_start"] is True

    assert fixed["switch_block"] == 600             # 等到曲目边界且缓冲达标
    assert fixed["gate_ready_at_switch"] is True
    assert fixed["buffered_at_switch"] == 12_000    # 250ms 水位
    assert fixed["waited_blocks_after_trigger"] == 60
    assert fixed["tail_bleed_samples"] == 0
    assert fixed["underrun_events"] == 0
    assert fixed["handoff_aligned_to_boundary"] is True


def test_buffer_gate_requires_threshold_and_first_frame():
    gate = gapless.BufferReadyGate(ready_samples=1000)
    assert gate.ready is False
    gate.feed([0.1] * 400)
    assert gate.ready is False  # 400 < 1000
    gate.feed([0.1] * 600)
    assert gate.ready is True  # 累计 1000

    empty = gapless.BufferReadyGate(ready_samples=10)
    empty.feed([])
    assert empty.first_frame_received is False
    assert empty.ready is False


def test_switch_decision_policy_contrast():
    unready = gapless.BufferReadyGate(12_000)
    unready.feed([0.0] * 960)
    wait = gapless.switch_decision(0.9, unready, policy="ready_gated")
    assert wait["should_switch"] is False
    assert wait["reason"] == "waiting_for_buffer_ready"

    legacy = gapless.switch_decision(0.9, unready, policy="progress_only")
    assert legacy["should_switch"] is True  # 旧策略无视缓冲

    ready = gapless.BufferReadyGate(12_000)
    ready.feed([0.0] * 12_000)
    go = gapless.switch_decision(1.0, ready, policy="ready_gated")
    assert go["should_switch"] is True
    assert go["reason"] == "progress_and_buffer_ready"


def test_gpl_buffer_ready_accepts_gate_object():
    gate = gapless.BufferReadyGate(100)
    gate.feed([0.0] * 200)
    result = gapless.gpl_buffer_ready(gate, progress=1.0)
    assert result["ok"] is True
    assert result["decision"]["should_switch"] is True


# ----------------------------------------------------------- 2. 队列版本预载

def test_preload_seed_report_version_contrast():
    report = gapless.demo_preload_version(1)
    assert report["ok"] is True
    assert all(report["checks"].values()), report["checks"]
    h = report["headline"]
    assert h["v1_preload_target"] == "song-b"
    assert h["next_after_reorder"] == "song-c"
    assert h["legacy_served_after_reorder"] == "song-b"  # 旧预载是旧下一首
    assert h["v2_preload_target"] == "song-c"
    assert h["stale_preloads_discarded"] == 2


def test_queue_version_monotonic_on_every_mutation():
    queue = gapless.QueueModel(["a", "b", "c"])
    assert queue.version == 1
    queue.reorder(["c", "a", "b"])
    assert queue.version == 2
    assert queue.next_key() == "b"  # 当前 a 位于索引 1，下一首是索引 2 的 b
    queue.move("c", 0)
    assert queue.version == 3
    queue.remove("b")
    assert queue.version == 4
    queue.insert("d")
    assert queue.version == 5
    versions = [m["version"] for m in queue.mutations]
    assert versions == sorted(versions)
    assert len(set(versions)) == len(versions)


def test_versioned_preloader_invalidates_and_refreshes():
    queue = gapless.QueueModel(["A", "B", "C"])
    preloader = gapless.VersionedPreloader()

    slot_v1 = preloader.refresh(queue)
    assert slot_v1["track_id"] == "B" and slot_v1["queue_version"] == 1
    assert preloader.handoff(queue)["track_id"] == "B"

    queue.reorder(["A", "C", "B"])  # 版本 2，新 next = C
    assert preloader.handoff(queue) is None  # 旧槽被版本守卫拒绝

    slot_v2 = preloader.refresh(queue)
    assert slot_v2["track_id"] == "C" and slot_v2["queue_version"] == 2
    assert preloader.stale_discarded == 1
    assert preloader.handoff(queue)["track_id"] == "C"

    before = preloader.refresh_count
    preloader.refresh(queue)  # 同版本同目标 -> 缓存命中
    assert preloader.refresh_count == before
    assert preloader.hit_count == 1


def test_legacy_preloader_keeps_stale_next_after_reorder():
    queue = gapless.QueueModel(["A", "B", "C"])
    legacy = gapless.LegacyPreloader()
    legacy.preload(queue)
    queue.reorder(["A", "C", "B"])
    assert legacy.handoff(queue)["track_id"] == "B"  # 重排后仍是旧下一首


# ----------------------------------------------------------- 3. 音频时钟校准

def test_clock_seed_report_no_jump_vs_legacy_jitter():
    report = gapless.demo_clock_align(1)
    assert report["ok"] is True
    assert all(report["checks"].values()), report["checks"]
    h = report["headline"]
    assert h["fixed_backtrack_count"] == 0
    assert h["fixed_jump_at_reopen_samples"] == 0
    assert h["fixed_final_position"] == 254_400
    assert h["legacy_backtrack_count"] == 2
    assert h["legacy_max_backtrack_samples"] == 297_600
    assert h["legacy_max_backtrack_ms"] == pytest.approx(6_200.0)


def test_audio_clock_reopen_rebases_without_backtrack():
    clock = gapless.AudioClock(48_000)
    clock.advance_device(240_000)  # 已播放 5s
    assert clock.position == 240_000
    clock.advance_wall(frames=57_600)  # 重开间隙墙钟走 1.2s
    assert clock.position == 240_000   # 墙钟不驱动媒体位置

    info = clock.reopen_device(new_device_frames=0)
    assert info["clock_source"] == "audio_device_sample_counter"
    assert info["jump_samples"] == 0
    assert clock.position == 240_000

    clock.advance_device(14_400)  # 新设备播放 0.3s
    assert clock.position == 254_400

    bar = gapless.ProgressBar()
    for position in [0, 24_000, 240_000, 240_000, 240_000, 254_400]:
        bar.sample(position)
    assert bar.backtrack_count == 0
    assert bar.is_monotonic()


def test_legacy_wall_clock_jumps_back_on_reopen():
    clock = gapless.WallClockProgress(48_000)
    clock.advance_wall(240_000)
    assert clock.position == 240_000
    clock.advance_wall(57_600)  # 间隙继续累加墙钟
    assert clock.position == 297_600
    clock.reopen()              # 新设备计数器归零被当成进度
    assert clock.position == 0
    assert 297_600 - 0 == 297_600


def test_progress_bar_counts_backtracks():
    bar = gapless.ProgressBar()
    for position in [100, 200, 150, 300, 100]:
        bar.sample(position)
    assert bar.backtrack_count == 2
    assert bar.max_backtrack_samples == 200


# ----------------------------------------------------------- 4. 设置变更即存

def test_setting_seed_report_persistence_and_kill_recovery():
    report = gapless.demo_setting_persist(1)
    assert report["ok"] is True
    assert all(report["checks"].values()), report["checks"]
    h = report["headline"]
    assert h["persist_calls"] == 4
    assert h["restored_bass_db"] == 5.5
    assert h["restored_treble_db"] == -2.5
    assert h["legacy_bass_after_kill_db"] == 0.0  # 旧实现被杀回到默认
    assert h["tmp_files_left"] == 0
    assert h["corrupt_recovered"] is True


def test_setting_store_every_change_persists_and_survives_restart(tmp_path):
    path = tmp_path / "eq.json"
    store = gapless.SettingStore(path)
    store.set_band("bass_150", 6.0)
    store.set_band("air_15k", -3.0)
    assert store.persist_count == 2

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["bands"]["bass_150"] == 6.0
    assert raw["bands"]["air_15k"] == -3.0
    assert raw["preset"] == "Custom"

    restarted = gapless.SettingStore(path)  # 模拟杀进程后重启
    assert restarted.data["bands"]["bass_150"] == 6.0
    assert restarted.data["bands"]["air_15k"] == -3.0
    assert restarted.data["preset"] == "Custom"
    assert list(tmp_path.glob("*.tmp-*")) == []


def test_setting_store_corrupt_file_falls_back_then_repairs(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{broken", encoding="utf-8")
    store = gapless.SettingStore(path)
    assert store.last_load_error is not None
    assert store.data["bands"]["bass_150"] == 0.0
    store.set_band("mid_1k", 2.0)
    reloaded = gapless.SettingStore(path)
    assert reloaded.last_load_error is None
    assert reloaded.data["bands"]["mid_1k"] == 2.0


def test_setting_preset_and_gain_clamping(tmp_path):
    store = gapless.SettingStore(tmp_path / "eq.json")
    store.apply_preset("BassBoost")
    assert store.data["preset"] == "BassBoost"
    assert store.data["bands"]["bass_150"] == 5.0
    store.set_band("bass_150", 999.0)
    assert store.data["bands"]["bass_150"] == gapless.EQ_GAIN_MAX
    store.set_band("treble_6k", -999.0)
    assert store.data["bands"]["treble_6k"] == gapless.EQ_GAIN_MIN
    with pytest.raises(KeyError):
        store.set_band("not_a_band", 1.0)


def test_gpl_setting_persist_custom_path(tmp_path):
    result = gapless.gpl_setting_persist(
        {"path": str(tmp_path / "e.json"), "changes": {"bass_150": 7.2}})
    assert result["ok"] is True
    assert result["restored"]["bands"]["bass_150"] == 7.2


# ----------------------------------------------------------- 5. 音频指纹去重

def test_fingerprint_identical_content_matches_but_songs_differ():
    song_a = gapless.synthesize_song(101)
    song_b = gapless.synthesize_song(202)
    fp_a = gapless.audio_fingerprint(song_a)
    fp_a_copy = gapless.audio_fingerprint(list(song_a))
    fp_b = gapless.audio_fingerprint(song_b)
    assert fp_a["id"] == fp_a_copy["id"]
    assert fp_a["id"] != fp_b["id"]
    assert gapless.fingerprint_similarity(fp_a, fp_b)["score"] < 0.3


def test_fingerprint_gain_variant_is_near_duplicate():
    song_a = gapless.synthesize_song(101)
    reencoded = [0.97 * x for x in song_a]
    sim = gapless.fingerprint_similarity(
        gapless.audio_fingerprint(song_a), gapless.audio_fingerprint(reencoded))
    assert sim["score"] >= gapless.FUZZY_THRESHOLD
    assert sim["near_duplicate"] is True


def test_fingerprint_seed_dedup_report_counts():
    report = gapless.demo_fingerprint_dedup(1)
    assert report["ok"] is True
    assert all(report["checks"].values()), report["checks"]
    h = report["headline"]
    assert h["library_size"] == 5
    assert h["path_dedup_unique"] == 5          # 旧路径去重完全漏判
    assert h["fingerprint_unique"] == 3
    assert h["duplicates_removed"] == 2
    assert h["exact_duplicates_removed"] == 1   # 两个目录的同一文件
    assert h["near_duplicates_merged"] == 1     # 转码副本
    assert h["reencode_similarity"] > 0.7
    assert h["song_b_similarity"] < 0.2
    assert h["song_c_similarity"] < 0.2

    a_group = next(g for g in report["dedup"]["groups"] if g["canonical_id"] == "song-a")
    assert a_group["member_count"] == 3
    assert a_group["exact_core_members"] == 2
    assert a_group["fuzzy_absorbed_members"] == 1
    assert set(a_group["paths"]) == {
        "/music/Library/Classical/Morning Album/01 - Morning Light.flac",
        "/music/PhoneBackup/Old Phone/Music/Morning Light - Copy.flac",
        "/music/Car USB/Morning Light [320kbps].mp3",
    }


def test_path_dedup_keeps_cross_directory_copies():
    library = gapless.build_library(1)
    report = gapless.dedup_by_path(library["tracks"])
    assert report["unique_count"] == 5
    assert report["removed_count"] == 0


def test_dedup_custom_identical_samples_across_paths():
    samples = gapless.synthesize_song(42)
    tracks = [
        {"id": "x", "path": "/a/song.flac", "samples": samples},
        {"id": "y", "path": "/b/other_dir/song.flac", "samples": list(samples)},
    ]
    report = gapless.dedup_tracks(tracks)
    assert report["unique_count"] == 1
    assert report["removed_count"] == 1
    assert report["groups"][0]["match"] == "exact_fingerprint"


def test_dedup_missing_fingerprint_falls_back_to_path():
    tracks = [{"id": "x", "path": "/music/same/song.flac"},
              {"id": "y", "path": "/music/same/song.flac"}]
    report = gapless.dedup_tracks(tracks)
    assert report["unique_count"] == 1
    assert report["fingerprint_unavailable"] == ["x", "y"]
    assert report["groups"][0]["match"] == "path_fallback"
    assert report["groups"][0]["member_count"] == 2


def test_non_finite_or_empty_fingerprint_is_none():
    assert gapless.audio_fingerprint([0.1, float("nan"), 0.2]) is None
    assert gapless.audio_fingerprint([]) is None


def test_load_gapless_reports_library_with_fingerprints():
    result = gapless.load_gapless(1)
    assert result["ok"] is True
    assert result["library_size"] == 5
    assert result["fingerprint_ready"] is True
    assert len(result["tracks"]) == 5
    assert all(t["fingerprint_id"] for t in result["tracks"])


# ----------------------------------------------------------- 6. 已播集合随机

def test_shuffle_seed_report():
    report = gapless.demo_shuffle_history(1)
    assert report["ok"] is True
    assert all(report["checks"].values()), report["checks"]
    h = report["headline"]
    keys = [f"track-{i}" for i in range(6)]
    assert h["within_round_repeats"] == 0
    assert h["consecutive_repeats"] == 0
    assert h["cycle_resets"] == 2
    assert len(h["first_round_order"]) == 6
    assert sorted(h["first_round_order"]) == sorted(keys)
    assert h["naive_repeat_draws_in_24"] > 0
    assert h["deterministic"] is True


def test_played_set_shuffler_round_permutations_and_cycles():
    keys = [f"t{i}" for i in range(5)]
    shuffler = gapless.PlayedSetShuffler(keys, seed=5)
    records = shuffler.draw_many(12)  # 两轮完整 + 第三轮 2 首
    rounds = shuffler.round_orders()
    for order in rounds.values():
        if len(order) == len(keys):
            assert sorted(order) == sorted(keys)
    assert shuffler.cycle_resets >= 2
    assert all(shuffler.history[i] != shuffler.history[i - 1]
               for i in range(1, len(shuffler.history)))
    assert max(r["played_count"] for r in records) <= len(keys)


def test_shuffle_seed_determinism():
    a = gapless.PlayedSetShuffler(["a", "b", "c"], seed=9).draw_many(10)
    b = gapless.PlayedSetShuffler(["a", "b", "c"], seed=9).draw_many(10)
    assert [r["track"] for r in a] == [r["track"] for r in b]


def test_naive_shuffle_without_history_repeats():
    report = gapless.naive_shuffle_draws(["a", "b", "c", "d", "e", "f"], seed=1, draws=24)
    assert len(report["sequence"]) == 24
    assert report["repeat_draws"] > 0


def test_gpl_shuffle_dict_config():
    result = gapless.gpl_shuffle_history(
        {"tracks": ["x", "y", "z"], "seed": 2, "draws": 7})
    assert result["ok"] is True
    assert len(result["order"]) == 7


# ----------------------------------------------------------- 端到端管线

def test_build_gapless_wires_all_subsystems():
    result = gapless.build_gapless(1)
    assert result["ok"] is True
    assert result["built"] is True
    assert result["track_ids"] == ["song-a", "song-b", "song-c"]
    assert result["queue_version"] == 1
    assert result["queue_next"] == "song-b"
    assert all(result["components_ok"].values())


def test_render_gapless_preserves_timeline_length():
    result = gapless.render_gapless(1)
    assert result["ok"] is True
    assert result["length_preserved"] is True
    assert result["total_blocks"] == 720
    assert result["switch_block"] == 600
    assert result["tail_bleed_samples"] == 0
    for segment in result["segments"]:
        assert segment["end_block"] - segment["start_block"] == segment["blocks"]


def test_validate_and_metrics_all_six_requirements_met():
    validated = gapless.validate_gapless(1)
    assert validated["ok"] is True
    assert validated["all_requirements_met"] is True
    assert all(validated["checks"].values())
    assert validated["valid_config"] is True
    assert validated["bad_config_rejected"] is True
    assert validated["bad_config_errors"]  # 坏配置确实报了错

    metrics = gapless.metrics_gapless(1)
    assert metrics["ok"] is True
    assert metrics["all_requirements_met"] is True
    assert all(metrics["checks"].values())
    assert metrics["audit_missing_kinds"] == []
    assert metrics["fingerprint"]["fingerprint_unique"] == 3
    assert metrics["buffer"]["fixed_tail_bleed_samples"] == 0
    assert metrics["preload"]["stale_preloads_applied"] == 0
    assert metrics["clock"]["fixed_backtrack_count"] == 0


def test_audit_trail_contains_every_required_stage():
    report = gapless.audit_gapless(1)
    assert report["ok"] is True
    assert report["all_stages_ran"] is True
    assert report["missing_event_kinds"] == []
    assert report["event_count"] >= 15
    kinds = {event["kind"] for event in report["events"]}
    assert {
        "library_loaded", "fingerprint_dedup", "queue_built", "preload_created",
        "queue_reordered", "preload_invalidated", "preload_refreshed",
        "buffer_progress_trigger", "buffer_ready", "switch_on_buffer_ready",
        "device_opened", "device_reopened", "clock_aligned",
        "settings_changed", "settings_persisted", "settings_restored",
        "shuffle_draw", "cycle_reset",
    } <= kinds
    json.dumps(report["events"], ensure_ascii=False)


def test_fallback_eight_safe_cases():
    report = gapless.fallback_gapless(1)
    assert report["ok"] is True
    assert report["all_safe"] is True
    assert report["all_errors_structured"] is True
    assert report["case_count"] >= 7
    assert report["safe_count"] == report["case_count"]
    assert all(case["safe"] for case in report["cases"])
    json.dumps(report, ensure_ascii=False)


def test_determinism_two_runs_identical():
    report = gapless.determinism_gapless(1)
    assert report["ok"] is True
    assert report["deterministic"] is True
    assert report["rerun_equal"] is True
    assert report["runs"] == 2
    assert len(report["signature"]) == 16


def test_replay_traces_match_recorded_script():
    report = gapless.replay_gapless(1)
    assert report["ok"] is True
    assert report["state_matches"] is True
    assert report["divergences"] == []
    assert report["replayed_actions"] == 12
    assert report["switch_sequence"][0]["block"] == 600
    assert report["switch_sequence"][0]["tail_bleed_samples"] == 0
    assert report["shuffle_order"]


def test_replay_accepts_serialized_script():
    script = gapless.build_action_script(1)
    report = gapless.replay_gapless({"script": script, "seed": 1})
    assert report["state_matches"] is True


def test_run_demo_assembles_reports_and_trace():
    demo = gapless.run_demo(1)
    assert set(demo["reports"]) == {
        "buffer_ready", "preload_version", "clock_align",
        "setting_persist", "fingerprint_dedup", "shuffle_history",
    }
    assert len(demo["script"]) == 12
    assert demo["events"] and demo["trace"]


# ----------------------------------------------------------- 脚本级端到端

def test_module_main_self_check_exits_zero():
    process = subprocess.run(
        [sys.executable, str(ROOT / "cross" / "gapless.py")],
        cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert process.returncode == 0, process.stdout[-2000:] + process.stderr[-2000:]
    assert "ALL_OK" in process.stdout


def test_smoke_script_all_pass():
    process = subprocess.run(
        [sys.executable, str(ROOT / "smoke_gapless.py")],
        cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert process.returncode == 0, process.stdout[-3000:] + process.stderr[-3000:]
    assert "ALL PASS" in process.stdout
