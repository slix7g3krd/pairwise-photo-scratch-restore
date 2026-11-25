import pytest
import imaging.scratch_restore as mod

CASES = [
    ("local_threshold", (1,)),
    ("structure_guided", (1,)),
    ("region_colorize", (1,)),
    ("unique_name", (1,)),
    ("path_consistent", (1,)),
    ("scale_by_resolution", (1,)),
    ("load_photo", (1,)),
    ("detect", (1,)),
    ("restore", (1,)),
    ("present", (1,)),
    ("validate_restore", (1,)),
    ("metrics", (1,)),
    ("audit", (1,)),
    ("fallback", (1,)),
    ("determinism", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
