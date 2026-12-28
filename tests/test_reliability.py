import numpy as np
import pandas as pd
import pytest

from agents.reliability_agent import ReliabilityAgent
from agents.site_qc_agent import SiteQCAgent
from common.config import Config
from models.inference import Outputs
from monitoring.drift_detection import FEATURES, detect_drift
from monitoring.metrics import (
    calibration_metrics,
    confusion_matrix,
    grading_metrics,
    quadratic_weighted_kappa,
    risk_coverage_curve,
    selective_metrics,
)
from preprocessing.image_quality import IMAGE_FEATURES
from reliability.abstention import choose_threshold
from reliability.calibration import fit_temperature, softmax
from reliability.orchestrator import (
    ACCEPT,
    HOLD,
    INVESTIGATE,
    NORMAL,
    RECALIBRATE,
    REFER,
    EventLog,
    ReliabilityOrchestrator,
)
from reliability.policy import Policy, PolicyStore
from reliability.uncertainty import NoveltyDetector


def make_policy(**changes) -> Policy:
    values = dict(
        temperature=1.0, confidence_threshold=0.7, disagreement_limit=0.1, novelty_limit=5.0,
        target_risk=0.15, target_met=True, baseline_ece=0.03,
    )
    return Policy(**{**values, **changes})


def reference_table(n=400, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    table = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    return table.assign(site=np.resize(["A", "B", "C"], n))


@pytest.fixture
def orchestrator(tmp_path):
    store = PolicyStore(tmp_path / "policies")
    store.add(make_policy(), reference_table())
    store.decide(1, True, "tester")
    return ReliabilityOrchestrator(store, EventLog(tmp_path / "log.jsonl"), tmp_path / "s.json")


GOOD = {"site": "B", "confidence": 0.9, "disagreement": 0.01, "novelty": 2.0}


# Metrics --------------------------------------------------------------------


def test_kappa_matches_known_values():
    assert quadratic_weighted_kappa(np.diag([5, 5, 5])) == pytest.approx(1)
    assert quadratic_weighted_kappa(np.array([[5, 5], [5, 5]])) == pytest.approx(0)
    assert quadratic_weighted_kappa(np.array([[0, 5], [5, 0]])) == pytest.approx(-1)


def test_metrics_match_scikit_learn():
    from sklearn.metrics import cohen_kappa_score, f1_score

    rng = np.random.default_rng(1)
    truth, guess = rng.integers(0, 5, 300), rng.integers(0, 5, 300)
    result = grading_metrics(confusion_matrix(truth, guess))
    assert result["qwk"] == pytest.approx(cohen_kappa_score(truth, guess, weights="quadratic"))
    assert result["macro_f1"] == pytest.approx(f1_score(truth, guess, average="macro"))


def test_ece_is_the_confidence_gap():
    probabilities = np.tile([0.9, 0.1], (100, 1))
    labels = np.array([0] * 70 + [1] * 30)
    assert calibration_metrics(probabilities, labels)["ece"] == pytest.approx(0.2)


def test_temperature_scaling_recovers_overconfidence():
    rng = np.random.default_rng(0)
    honest = rng.normal(size=(20000, 5)) * 1.5
    labels = np.array([rng.choice(5, p=p) for p in softmax(honest)])
    assert fit_temperature(honest * 3, labels) == pytest.approx(3, rel=0.05)


# Abstention -----------------------------------------------------------------


def test_threshold_respects_the_risk_target():
    rng = np.random.default_rng(0)
    confidence = rng.uniform(0.2, 1, 4000)
    correct = rng.uniform(size=4000) < confidence
    everything = np.ones(4000, dtype=bool)
    choice = choose_threshold(confidence, correct, everything, 0.15, 50)
    assert choice["target_met"] and choice["risk_upper_bound"] <= 0.15
    accepted = confidence >= choice["threshold"]
    assert (~correct[accepted]).mean() == pytest.approx(choice["observed_risk"])
    # Accepting errors 1-confidence on average, the best threshold is close to 0.7.
    assert choice["threshold"] == pytest.approx(0.7, abs=0.08)


def test_threshold_reports_an_impossible_target():
    confidence = np.linspace(0.2, 1, 500)
    wrong = np.zeros(500, dtype=bool)
    choice = choose_threshold(confidence, wrong, np.ones(500, dtype=bool), 0.1, 50)
    assert not choice["target_met"]


def test_tied_confidence_is_accepted_or_refused_together():
    confidence = np.full(200, 0.8)
    correct = np.arange(200) >= 5
    choice = choose_threshold(confidence, correct, np.ones(200, dtype=bool), 0.15, 50)
    assert choice["coverage"] == 1


def test_selective_metrics_and_curve():
    accepted = np.array([True, True, False, False])
    result = selective_metrics(accepted, np.array([0, 1, 0, 2]), np.array([0, 3, 2, 2]))
    assert result["coverage"] == 0.5 and result["selective_risk"] == 0.5
    assert result["missed_referable"] == 1
    assert result["missed_referable_without_abstention"] == 2
    assert risk_coverage_curve(np.array([0.9, 0.1]), np.array([True, False]))[-1]["risk"] == 0.5


# Orchestrator ---------------------------------------------------------------


def test_orchestrator_accepts_and_refers(orchestrator):
    assert orchestrator.decide_abstention(GOOD).action == ACCEPT
    for change in ({"confidence": 0.5}, {"disagreement": 0.5}, {"novelty": 50.0},
                   {"quality_issues": ["blurred"]}):
        decision = orchestrator.decide_abstention({**GOOD, **change})
        assert decision.action == REFER and len(decision.reasons) == 1
    assert len(orchestrator.log.read()) == 5


def test_a_policy_that_misses_its_target_accepts_nothing(orchestrator):
    orchestrator.store.add(make_policy(target_met=False), reference_table())
    orchestrator.store.decide(2, True, "tester")
    assert orchestrator.decide_abstention(GOOD).action == REFER
    assert not make_policy(target_met=False).accepts(pd.Series([1.0]), 0.0, 0.0).any()


def test_critical_drift_holds_the_site_until_a_person_acts(orchestrator):
    result = orchestrator.assess_reliability({"site": "B", "drift_severity": "critical"})
    assert result["action"] == INVESTIGATE
    assert orchestrator.decide_abstention(GOOD).action == REFER
    assert orchestrator.decide_abstention({**GOOD, "site": "A"}).action == ACCEPT
    # Drift going away does not lift the hold.
    orchestrator.assess_reliability({"site": "B", "drift_severity": "none"})
    assert orchestrator.site_status("B") == HOLD

    orchestrator.store.add(make_policy(scope="B", confidence_threshold=0.85), reference_table())
    text = orchestrator.recommend_recalibration(
        {"site": "B", "needs_change": True, "candidate_version": 2}
    )
    assert text["action"] == RECALIBRATE
    assert orchestrator.store.active("B").version == 1  # a candidate changes nothing
    orchestrator.decide_policy(2, True, "tester")
    assert orchestrator.store.active("B").version == 2
    assert orchestrator.store.active("A").version == 1
    assert orchestrator.site_status("B") == NORMAL


def test_a_policy_is_decided_once_and_by_a_named_person(orchestrator):
    orchestrator.store.add(make_policy(), reference_table())
    with pytest.raises(ValueError):
        orchestrator.decide_policy(2, True, "  ")
    orchestrator.decide_policy(2, False, "tester")
    with pytest.raises(ValueError):
        orchestrator.decide_policy(2, True, "tester")
    with pytest.raises(KeyError):
        orchestrator.decide_policy(9, True, "tester")
    assert orchestrator.store.active().version == 1


# Drift and quality ----------------------------------------------------------


def test_drift_is_found_only_when_present():
    reference = reference_table()
    assert detect_drift(reference, reference_table(seed=5), 50)["severity"] == "none"
    moved = reference_table(seed=5)
    moved["brightness"] += 1.5
    assert detect_drift(reference, moved, 50)["severity"] == "warning"
    moved[FEATURES[:5]] += 1.5
    assert detect_drift(reference, moved, 50)["severity"] == "critical"
    assert detect_drift(reference, moved.head(10), 50)["severity"] == "insufficient_data"


def test_novelty_grows_with_distance():
    rng = np.random.default_rng(0)
    detector = NoveltyDetector.fit(rng.normal(size=(500, 60)))
    near = detector.score(rng.normal(size=(200, 60)))
    far = detector.score(rng.normal(size=(200, 60)) + 3)
    assert near.mean() == pytest.approx(2, rel=0.25)
    assert far.min() > near.max()


def test_quality_agent_names_the_problem():
    rng = np.random.default_rng(0)
    table = pd.DataFrame(
        {k: rng.normal(100, 5, 1000) for k in ("brightness", "contrast", "sharpness")}
    )
    agent = SiteQCAgent.fit(table)
    assert agent.issues({"brightness": 100, "contrast": 100, "sharpness": 100}) == []
    assert agent.issues({"brightness": 10, "contrast": 100, "sharpness": 1}) == [
        "too dark", "blurred",
    ]


# The recalibration loop -----------------------------------------------------


def labelled_outputs(n: int, noise: float, seed: int, overconfidence: float = 1.0) -> Outputs:
    """Model outputs whose confidence is honest when overconfidence is 1."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, 5)) * noise
    labels = np.array([rng.choice(5, p=p) for p in softmax(logits)])
    table = pd.DataFrame({name: rng.normal(100, 5, n) for name in IMAGE_FEATURES})
    table = table.assign(
        grade=labels, site="B", image_id=np.arange(n).astype(str),
        patient_id=np.repeat(np.arange(n // 2), 2).astype(str),
    )
    features = rng.normal(size=(n, 20))
    return Outputs(logits * overconfidence, rng.uniform(0, 0.05, n), features, table)


def test_agent_proposes_a_validated_candidate_and_waits(orchestrator, tmp_path):
    detector = NoveltyDetector.fit(np.random.default_rng(1).normal(size=(400, 20)))
    agent = ReliabilityAgent(orchestrator, detector, Config(output_dir=tmp_path))
    orchestrator.store.keep_only(0)
    limits = SiteQCAgent.fit(labelled_outputs(400, 4, 3).table).limits
    first = make_policy(quality_limits=limits, evidence={"threshold_selection": {"coverage": 0.6}})
    orchestrator.store.add(first, reference_table())
    orchestrator.store.decide(1, True, "tester")

    healthy = agent.investigate("B", labelled_outputs(1200, 4, 4))
    assert healthy["recommendation"]["candidate_version"] is None

    broken = agent.investigate("B", labelled_outputs(1200, 4, 5, overconfidence=8))
    assert broken["recommendation"]["action"] == RECALIBRATE
    candidate = orchestrator.store.get(2)
    assert candidate.status == "candidate" and candidate.scope == "B"
    assert candidate.temperature == pytest.approx(8, rel=0.25)
    assert orchestrator.store.active("B").version == 1

    hopeless = agent.investigate("B", labelled_outputs(1200, 0.1, 6, overconfidence=30))
    assert hopeless["recommendation"]["action"] == INVESTIGATE
    assert orchestrator.store.versions() == [1, 2]
