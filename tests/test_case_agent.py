import numpy as np
import pytest

from agents.case_agent import (
    ENHANCE,
    SECOND_OPINION,
    VIEWS,
    LoopSettings,
    default_settings,
    examine,
    examine_all,
    fit_loop,
    summarize,
)
from agents.tools import Look, enhance
from preprocessing.image_quality import measure
from reliability.orchestrator import ACCEPT, HOLD, REFER, WATCH, case_priority
from reliability.policy import Policy
from scripts.make_standin_data import draw

FINE = {"brightness": 100, "contrast": 30, "sharpness": 50}
DARK = {**FINE, "brightness": 5}
LIMITS = {"brightness": [20, 200], "contrast": [5, 1e12], "sharpness": [5, 1e12]}
POLICY = Policy(
    temperature=1.0, confidence_threshold=0.8, disagreement_limit=0.1, novelty_limit=5.0,
    target_risk=0.15, target_met=True, baseline_ece=0.03, version=1, quality_limits=LIMITS,
)
SETTINGS = LoopSettings(1, 0.8, 0.6, 1.0, True)


def says(grade: int, confidence: float) -> np.ndarray:
    probabilities = np.full(5, (1 - confidence) / 4)
    probabilities[grade] = confidence
    return np.log(probabilities)


def look(first, views=None, peer=None, measurements=FINE, novelty=2.0) -> Look:
    views = np.tile(first if views is None else views, (8, 1))
    return Look(first, 0.0, novelty, measurements, views, first if peer is None else peer)


def never():
    raise AssertionError("The agent used a tool it did not need")


def test_a_clear_picture_needs_no_tools():
    clear = Look(says(0, 0.95), 0.0, 2.0, FINE, never, never)
    case = examine(clear, never, POLICY, SETTINGS)
    assert case.action == ACCEPT and case.prediction == 0 and case.tools_used == []


def test_an_unsure_picture_is_accepted_when_the_views_agree():
    case = examine(look(says(2, 0.6), says(2, 0.9)), never, POLICY, SETTINGS)
    assert case.action == ACCEPT and case.tools_used == [VIEWS]


def test_the_second_model_settles_a_disagreement():
    case = examine(look(says(2, 0.75), says(1, 0.4), says(2, 0.99)), never, POLICY, SETTINGS)
    assert case.tools_used == [VIEWS, SECOND_OPINION]
    assert case.prediction == 2 and case.action == ACCEPT


def test_the_agent_gives_up_and_flags_possible_severe_disease():
    case = examine(look(says(0, 0.4), says(4, 0.4), says(2, 0.4)), never, POLICY, SETTINGS)
    assert case.action == REFER and case.tools_used == [VIEWS, SECOND_OPINION]
    assert case_priority(case) == "high"


def test_a_dark_picture_is_enhanced_and_double_checked():
    dark, better = look(says(1, 0.9), measurements=DARK), look(says(3, 0.95))
    case = examine(dark, lambda: better, POLICY, SETTINGS)
    assert case.action == ACCEPT and case.prediction == 3
    assert case.tools_used == [ENHANCE, VIEWS]
    failed = examine(dark, lambda: dark, POLICY, SETTINGS)
    assert failed.action == REFER and failed.tools_used == [ENHANCE]


def test_site_status_changes_the_loop():
    clear = look(says(0, 0.95))
    assert examine(clear, never, POLICY, SETTINGS, WATCH).tools_used == [VIEWS]
    held = examine(clear, never, POLICY, SETTINGS, HOLD)
    assert held.action == REFER and held.tools_used == []


def test_without_validated_limits_the_loop_never_adds_accepted_cases():
    plain = default_settings(POLICY)
    assert examine(look(says(2, 0.6), says(2, 0.9)), never, POLICY, plain).action == REFER
    assert examine(look(says(2, 0.9)), never, POLICY, plain).action == ACCEPT


def simulated(n: int, helpful: bool, seed: int = 0):
    """Half the pictures are clear. For the rest, the views are right only if helpful."""
    rng = np.random.default_rng(seed)
    labels, looks = rng.integers(0, 5, n), []
    for number, label in enumerate(labels):
        other = (label + 1) % 5
        if number % 2:
            looks.append(look(says(label, 0.95)))
        else:
            seen = label if helpful else other
            looks.append(look(says(seen, 0.5), says(seen, 0.9)))
    return looks, looks, labels


def test_loop_limits_add_cases_only_when_the_tools_help():
    looks, better, labels = simulated(400, helpful=True)
    good = fit_loop(looks, better, labels, POLICY, 1.0, 50)
    assert summarize(examine_all(looks, better, POLICY, good), labels)["coverage"] == 1
    looks, better, labels = simulated(400, helpful=False)
    bad = fit_loop(looks, better, labels, POLICY, 1.0, 50)
    assert summarize(examine_all(looks, better, POLICY, bad), labels)["coverage"] == 0.5


def test_loop_limits_must_also_hold_on_stressed_pictures():
    normal, stress = simulated(400, helpful=True), simulated(400, helpful=False, seed=1)
    settings = fit_loop(*normal, POLICY, 1.0, 50, stress)
    accepted = summarize(examine_all(*stress[:2], POLICY, settings), stress[2])
    assert accepted["selective_risk"] <= POLICY.target_risk


def test_enhancement_restores_typical_colours():
    image = draw(2, np.random.default_rng(0), 160)[:, :, ::-1]
    normal = measure(image)
    dull = (image * np.array([0.9, 0.7, 0.6])).astype(np.uint8)
    fixed = measure(enhance(dull, normal))
    for colour in ("red", "green", "blue"):
        assert fixed[colour] == pytest.approx(normal[colour], rel=0.05)
