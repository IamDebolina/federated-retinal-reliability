"""The first page of the app must never show a grade that the agents did not accept."""

import pytest

from dashboard.home import HEADLINES, past_mistakes, result_card


def result(**changes) -> dict:
    return {
        "decision": "AI_PREDICTION", "prediction": 2, "confidence": 0.91, "priority": "routine",
        "quality_issues": [], "unfamiliar": False, "wrong_colours": False,
        "site_status_before": "normal", **changes,
    }


@pytest.mark.parametrize("grade", range(5))
def test_an_accepted_grade_is_explained(grade):
    card = result_card(result(prediction=grade))
    assert HEADLINES[grade] in card and "91%" in card


@pytest.mark.parametrize("changes, expected", [
    ({}, "not sure enough"),
    ({"quality_issues": ["blurred"]}, "blurred"),
    ({"unfamiliar": True}, "looks different"),
    ({"site_status_before": "hold"}, "paused"),
    ({"priority": "high"}, "don't wait"),
])
def test_a_referred_photo_shows_the_reason_and_no_grade(changes, expected):
    card = result_card(result(decision="CLINICIAN_REVIEW", **changes))
    assert expected in card and not any(title in card for title in HEADLINES)


def test_a_photo_of_something_else_gets_no_answer():
    card = result_card(result(wrong_colours=True))
    assert "does not look like" in card and not any(title in card for title in HEADLINES)


def test_known_mistakes_are_told():
    risk = {name: {"loop": {"selective_risk": value}}
            for name, value in (("internal_test", 0.153), ("site_D", 0.269))}
    assert "15 of 100" in past_mistakes({"loop": risk}) and "27 of 100" in past_mistakes(
        {"loop": risk})
    assert past_mistakes({}) == ""
