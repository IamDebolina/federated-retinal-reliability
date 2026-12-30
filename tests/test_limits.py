"""The other error limits must never mix up pictures or results."""

import numpy as np
import pandas as pd

from agents import tools
from common.config import Config
from common.io import save_json
from experiments.limits import _main_row
from monitoring.simulate_shift import shift_site
from preprocessing.image_quality import measure
from preprocessing.site_data import SiteData


class CountingToolbox(tools.Toolbox):
    def __init__(self):
        self.typical, self.calls = {"red": 90, "green": 60, "blue": 40, "sharpness": 50}, 0

    def _look_at_batch(self, images):
        self.calls += 1
        return [float(image.mean()) for image in images]


def test_looks_are_reused_only_for_the_same_pictures():
    images = np.random.default_rng(0).integers(20, 200, (6, 48, 48, 3), dtype=np.uint8)
    table = pd.DataFrame([measure(image) for image in images]).assign(row=range(6), grade=0)
    data = SiteData(images, table)
    toolbox = CountingToolbox()
    with tools.remember_looks():
        first = toolbox.look_at_all(data)
        assert toolbox.look_at_all(data) == first and toolbox.calls == 2
        assert toolbox.look_at_all(shift_site(data, 1)) != first and toolbox.calls == 4
    toolbox.look_at_all(data)
    assert toolbox.calls == 6  # nothing is remembered outside the block


def test_a_failed_main_limit_accepts_nothing_on_confidence(tmp_path):
    config = Config(output_dir=tmp_path)
    saved = {"n": 10, "accepted": 4, "coverage": 0.4, "referral_rate": 0.6,
             "selective_risk": 0.2, "missed_referable": 1, "risk_without_abstention": 0.4}
    save_json(config.path("evaluation", "final.json"), {
        "reliability": {name: {"confidence_only": saved} for name in ("internal_test", "site_D")},
        "loop": {}, "ablation": {},
    })
    save_json(config.path("reliability", "loop.json"), {"settings": {"target_met": False}})
    for met, accepted in ((False, 0), (True, 4)):
        threshold = {"threshold": {"target_met": met}}
        save_json(config.path("reliability", "calibration.json"), threshold)
        row = _main_row(config)["confidence_only"]["site_D"]
        assert row["accepted"] == accepted and (row["selective_risk"] is None) == (not met)
