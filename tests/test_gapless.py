import pytest
import cross.gapless as mod

CASES = [
    ("gpl_buffer_ready", (1,)),
    ("gpl_preload_version", (1,)),
    ("gpl_clock_align", (1,)),
    ("gpl_setting_persist", (1,)),
    ("gpl_fingerprint_dedup", (1,)),
    ("gpl_shuffle_history", (1,)),
    ("load_gapless", (1,)),
    ("build_gapless", (1,)),
    ("render_gapless", (1,)),
    ("validate_gapless", (1,)),
    ("metrics_gapless", (1,)),
    ("audit_gapless", (1,)),
    ("fallback_gapless", (1,)),
    ("determinism_gapless", (1,)),
    ("replay_gapless", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
