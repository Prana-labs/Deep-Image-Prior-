import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import pytest


@pytest.fixture(scope="session")
def images():
    """Real test images (clean + seeded noisy) plus synthetic edge cases, all (H,W,3) float32."""
    from dip import data
    out = {}
    for name in ["image_F16_512rgb", "image_House256rgb", "kodim01"]:
        x = data.load_clean(name)
        np.random.seed(0)
        y = data.make_noisy(x, 25)
        out[name + "_clean"] = (x.transpose(1, 2, 0).copy(), y.transpose(1, 2, 0).copy())
        out[name + "_noisy"] = (y.transpose(1, 2, 0).copy(), y.transpose(1, 2, 0).copy())
    rng = np.random.default_rng(1)
    ref = out["image_F16_512rgb_noisy"][1]
    out["uniform_random"] = (rng.random((512, 512, 3), dtype=np.float32), ref)
    out["near_constant"] = ((0.5 + 1e-3 * rng.standard_normal((512, 512, 3))).astype(np.float32), ref)
    out["smooth_ramp"] = (np.broadcast_to(np.linspace(0, 1, 512, dtype=np.float32)[None, :, None], (512, 512, 3)).copy(), ref)
    return out
