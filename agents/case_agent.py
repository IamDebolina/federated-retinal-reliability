"""The case agent: a loop that keeps examining one picture until it is sure or gives up.

    observe   the quality agent and the grader look at the picture
    decide    compare what they found with the approved limits
    act       pick the next tool for the problem that is open
    repeat    until the evidence is good enough, or no tool is left

It follows fixed rules, not an LLM. Its limits are chosen on validation images.
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np

from agents.site_qc_agent import SiteQCAgent
from agents.tools import Look
from common.config import CLASS_NAMES
from common.io import load_json, save_json
from monitoring.metrics import selective_metrics
from reliability.abstention import wilson_upper
from reliability.calibration import softmax
from reliability.orchestrator import ACCEPT, HOLD, NORMAL, REFER
from reliability.policy import Policy, PolicyStore

ENHANCE, VIEWS, SECOND_OPINION = "enhance", "views", "second_opinion"
ALL_TOOLS = (ENHANCE, VIEWS, SECOND_OPINION)


@dataclass
class LoopSettings:
    """Limits of the loop for one policy version."""

    policy_version: int
    direct_threshold: float  # accept at once at or above this confidence
    loop_threshold: float | None  # accept after re-examination; None means never
    peer_temperature: float
    target_met: bool
    evidence: dict = field(default_factory=dict)


@dataclass
class Step:
    agent: str
    title: str
    detail: str
    outcome: str  # "ok", "problem", "action" or "final"


@dataclass
class Case:
    action: str
    prediction: int
    probabilities: np.ndarray
    reasons: list[str]
    tools_used: list[str]
    steps: list[Step]
    enhanced: bool
    worst_grade: int  # the most severe grade any opinion suggested

    @property
    def confidence(self) -> float:
        return float(self.probabilities[self.prediction])

    def trace(self) -> list[dict]:
        return [asdict(step) for step in self.steps]


def default_settings(policy: Policy) -> LoopSettings:
    """Used when a policy has no validated loop: the agent looks further but never accepts."""
    return LoopSettings(
        policy.version, policy.confidence_threshold, None, policy.temperature, policy.target_met
    )


def save_settings(store: PolicyStore, settings: LoopSettings) -> None:
    save_json(store.loop_path(settings.policy_version), asdict(settings))


def load_settings(store: PolicyStore, policy: Policy) -> LoopSettings:
    path = store.loop_path(policy.version)
    return LoopSettings(**load_json(path)) if path.exists() else default_settings(policy)


def _describe(probabilities: np.ndarray) -> str:
    grade = int(probabilities.argmax())
    return f"{CLASS_NAMES[grade]} ({probabilities[grade]:.1%})"


def _picture_problems(look: Look, policy: Policy) -> list[str]:
    problems = []
    if policy.quality_limits:
        found = SiteQCAgent(policy.quality_limits).issues(look.measurements)
        problems += [f"the picture is {issue}" for issue in found]
    if look.novelty > policy.novelty_limit:
        problems.append("the picture looks unlike those the model was calibrated on")
    return problems


def examine(
    look: Look,
    enhanced_look: Callable[[], Look],
    policy: Policy,
    settings: LoopSettings,
    status: str = NORMAL,
    tools: tuple[str, ...] = ALL_TOOLS,
) -> Case:
    """Run the loop on one picture."""
    steps: list[Step] = []
    used: list[str] = []
    first = softmax(look.logits[None], policy.temperature)[0]
    opinions = [first]

    def finish(action: str, reasons: list[str], probabilities: np.ndarray) -> Case:
        title = "Accept the AI grade" if action == ACCEPT else "Send to a clinician"
        steps.append(Step("Reliability agent", title, "; ".join(reasons), "final"))
        return Case(
            action, int(probabilities.argmax()), probabilities, reasons, used, steps,
            ENHANCE in used, max(int(o.argmax()) for o in [first, *opinions]),
        )

    # Observe
    problems = _picture_problems(look, policy)
    steps.append(
        Step("Quality agent", "Check the picture",
             "Problem: " + "; ".join(problems) if problems else "The picture is usable",
             "problem" if problems else "ok")
    )
    steps.append(Step("Grader", "Grade the picture", _describe(first), "ok"))

    # Decide
    if status == HOLD:
        return finish(REFER, ["The site is on hold after a reliability alert"], first)
    if not settings.target_met:
        return finish(REFER, ["No approved limits meet the error target yet"], first)

    # Act on a problem with the picture itself
    if problems:
        if ENHANCE not in tools:
            return finish(REFER, problems, first)
        used.append(ENHANCE)
        look = enhanced_look()
        problems = _picture_problems(look, policy)
        opinions = [softmax(look.logits[None], policy.temperature)[0]]
        steps.append(
            Step("Reliability agent", "Tool: enhance the picture",
                 f"Corrected colour and sharpness, then graded again: {_describe(opinions[0])}. "
                 + ("Still a problem: " + "; ".join(problems) if problems else "Problem solved"),
                 "action")
        )
        if problems:
            return finish(REFER, [f"After enhancement, {p}" for p in problems], opinions[0])
        title, doubt = "Double-check", "An enhanced picture always needs a second check"
    else:
        confidence = float(first.max())
        doubts = []
        if confidence < settings.direct_threshold:
            doubts.append(
                f"Confidence {confidence:.1%} is below {settings.direct_threshold:.1%}"
            )
        if look.disagreement > policy.disagreement_limit:
            doubts.append("The model disagrees with itself")
        if status != NORMAL:
            doubts.append("The site is being watched, so every grade is double-checked")
        if not doubts:
            return finish(ACCEPT, ["Confident at first look, all checks passed"], first)
        title, doubt = "Not sure yet, look further", "; ".join(doubts)
    steps.append(Step("Reliability agent", title, doubt, "problem"))

    # Gather more opinions until they agree with enough confidence
    for tool in (VIEWS, SECOND_OPINION):
        if tool not in tools or settings.loop_threshold is None:
            continue
        used.append(tool)
        if tool == VIEWS:
            opinion = softmax(look.view_logits, policy.temperature).mean(axis=0)
            title, text = "Tool: look from 8 angles", "Average of 8 turned and mirrored views"
        else:
            opinion = softmax(look.peer_logits[None], settings.peer_temperature)[0]
            title, text = "Tool: ask a second model", "The other federated model says"
        opinions.append(opinion)
        combined = np.mean(opinions, axis=0)
        grade = int(combined.argmax())
        votes = sum(int(o.argmax()) == grade for o in opinions)
        steps.append(
            Step("Reliability agent", title,
                 f"{text}: {_describe(opinion)}. All opinions together: {_describe(combined)}, "
                 f"{votes} of {len(opinions)} agree", "action")
        )
        if votes >= 2 and combined[grade] >= settings.loop_threshold:
            reason = (
                f"{votes} of {len(opinions)} opinions agree at {combined[grade]:.1%} confidence"
            )
            return finish(ACCEPT, [reason], combined)
    combined = np.mean(opinions, axis=0)
    if settings.loop_threshold is None:
        reason = f"{doubt}. Re-examination is not validated for this policy"
    else:
        reason = "Still unsure after every available check"
    return finish(REFER, [reason], combined)


def examine_all(looks, enhanced, policy, settings, status=NORMAL, tools=ALL_TOOLS) -> list[Case]:
    return [
        examine(look, lambda better=better: better, policy, settings, status, tools)
        for look, better in zip(looks, enhanced)
    ]


def summarize(cases: list[Case], labels: np.ndarray) -> dict:
    """Coverage and error of a set of cases, plus how often each tool was used."""
    accepted = np.array([case.action == ACCEPT for case in cases])
    predictions = np.array([case.prediction for case in cases])
    used = {tool: sum(tool in case.tools_used for case in cases) for tool in ALL_TOOLS}
    looped = np.array([len(case.tools_used) > 0 for case in cases])
    return {
        **selective_metrics(accepted, predictions, labels),
        "tools": used,
        "re_examined": int(looped.sum()),
        "accepted_after_re_examination": int((looped & accepted).sum()),
        "wrong_after_re_examination": int((looped & accepted & (predictions != labels)).sum()),
    }


def fit_loop(
    looks, enhanced, labels: np.ndarray, policy: Policy, peer_temperature: float,
    min_accepted: int, stress: tuple | None = None,
) -> LoopSettings:
    """Choose both thresholds together: the most accepted cases within the same error target.

    The plain policy (no re-examination) is one of the options, so on these images the loop is
    never worse. The target covers all accepted cases, with the same safety margin as the
    policy. The cases that only the loop accepts must also stay under it on their own, so they
    cannot hide behind the easy ones.

    stress holds the same kind of data (looks, enhanced, labels) with a simulated camera change.
    Few normal pictures need enhancement, so this is where that tool has to prove itself: the
    error among accepted stressed pictures must stay under the target too.
    """
    confidence = np.array([softmax(k.logits[None], policy.temperature)[0].max() for k in looks])
    above = confidence[confidence >= policy.confidence_threshold]
    quantiles = np.linspace(0, 0.9, 7)
    direct = np.unique(np.quantile(above, quantiles)) if len(above) else np.array([1.0])
    direct = np.append(direct, 1.01)  # 1.01: nothing is accepted at first look
    later = np.linspace(0.45, 0.95, 11)
    options = [(policy.confidence_threshold, None)] if policy.target_met else []
    options += [(float(a), float(b)) for a in direct for b in later]

    plain = examine_all(looks, enhanced, policy, default_settings(policy))
    best, chosen = None, None
    for direct_threshold, loop_threshold in options:
        trial = LoopSettings(
            policy.version, direct_threshold, loop_threshold, peer_temperature, True
        )
        cases = examine_all(looks, enhanced, policy, trial)
        result = summarize(cases, labels)
        if result["accepted"] < min_accepted:
            continue
        errors = np.array(round(result["selective_risk"] * result["accepted"]))
        upper = float(wilson_upper(errors, np.array(result["accepted"])))
        rescued = [
            case.prediction != label
            for case, label, before in zip(cases, labels, plain)
            if case.action == ACCEPT and before.action != ACCEPT
        ]
        if upper > policy.target_risk or sum(rescued) > policy.target_risk * len(rescued):
            continue
        if stress and loop_threshold is not None:
            stressed = summarize(examine_all(*stress[:2], policy, trial), stress[2])
            if (stressed["selective_risk"] or 0) > policy.target_risk:
                continue
            result["stress"] = stressed
        result.update(newly_accepted=len(rescued), wrong_newly_accepted=int(sum(rescued)))
        if best is None or result["accepted"] > best["accepted"]:
            best, chosen = {**result, "risk_upper_bound": upper}, trial
    if chosen is None:
        settings = default_settings(policy)
        settings.target_met = False
        settings.peer_temperature = peer_temperature
        return settings
    chosen.evidence = best
    return chosen
