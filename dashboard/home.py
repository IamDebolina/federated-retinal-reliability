"""The first page, for everyone: put in one photo, get the result in plain words."""

import base64
import hashlib
import html

import streamlit as st

from common.config import CLASS_NAMES

HEADLINES = [
    "No signs of diabetic retinopathy found",
    "Signs of mild diabetic retinopathy",
    "Signs of moderate diabetic retinopathy",
    "Signs of severe diabetic retinopathy",
    "Signs of proliferative (advanced) diabetic retinopathy",
]
MEANINGS = [
    "The AI did not see changes from diabetes in this photo. It can miss things, so regular eye "
    "checks still matter.",
    "The AI saw small, early changes. They are worth mentioning at the next eye check.",
    "The AI saw clear changes. An eye specialist should look at this photo.",
    "The AI saw many changes. An eye specialist should look at this photo soon.",
    "The AI saw signs of the most advanced stage. An eye specialist should look at this photo "
    "as soon as possible.",
]
SCALE = ["None", "Mild", "Moderate", "Severe", "Advanced"]
SCALE_COLORS = ["#2f8f6b", "#8aa63a", "#d99a1c", "#d4682a", "#b93a3a"]
QUALITY = {
    "too dark": "The photo is too dark.",
    "too bright": "The photo is too bright.",
    "very low contrast": "The photo looks washed out.",
    "blurred": "The photo is blurred.",
}
# The agents' step titles in everyday words. Titles that are missing here are shown as they are.
STEPS = {
    "Check the picture": "Checked the photo quality",
    "Grade the picture": "Looked for signs of disease",
    "Tool: enhance the picture": "Corrected the colours and sharpness, then looked again",
    "Tool: look from 8 angles": "Looked at the photo from 8 angles",
    "Tool: ask a second model": "Asked a second AI model",
    "Accept the AI grade": "Decided that the answer is sure enough",
    "Send to a clinician": "Decided that a specialist should look",
    "Record and watch for drift": "Saved the case and checked for unusual photos",
}

STYLE = """
<style>
.block-container {padding-top: 3.2rem;}
[data-testid="stFileUploaderDropzone"] {min-height: 130px; border-radius: 16px;
  border: 2px dashed #9dbdb9; padding: 24px; align-items: center; justify-content: center;}
.frr-top h1 {font-size: 2.3rem; line-height: 1.15; font-weight: 700; margin: 0; padding: 0;}
.frr-top p {font-size: 1.08rem; color: #4d5b5b; margin: .6rem 0 0;}
.frr-note {color: #5d6a6a; font-size: .92rem; margin: .2rem 0 0;}
.frr-card {border-radius: 18px; padding: 26px 28px; border: 1px solid; margin-bottom: 4px;}
.frr-ok {background: #eef7f3; border-color: #c3e2d5;}
.frr-refer {background: #fdf5e6; border-color: #eed9ac;}
.frr-tag {font-size: .9rem; font-weight: 600; margin: 0 0 8px;}
.frr-ok .frr-tag {color: #1d6b50;} .frr-refer .frr-tag {color: #8a5a00;}
.frr-card h2 {font-size: 1.65rem; line-height: 1.25; margin: 0; padding: 0; font-weight: 700;}
.frr-card p {font-size: 1.04rem; margin: 10px 0 0; line-height: 1.5;}
.frr-urgent {background: #fbe9e7; color: #8e2b22; border-radius: 10px; padding: 10px 14px;}
.frr-scale {display: grid; grid-template-columns: repeat(5, 1fr); gap: 5px; margin-top: 20px;}
.frr-scale div {font-size: .82rem; color: #5d6a6a; text-align: center;}
.frr-scale i {display: block; height: 9px; border-radius: 5px; background: #d9e2df;
  margin-bottom: 6px;}
.frr-scale .on {font-weight: 700; color: #1c2b2b;}
.frr-steps {list-style: none; margin: 0; padding: 0;}
.frr-steps li {border-left: 2px solid #cfdcda; padding: 0 0 18px 18px; margin-left: 6px;
  position: relative;}
.frr-steps li:last-child {border-color: transparent; padding-bottom: 0;}
.frr-steps li::before {content: ""; position: absolute; left: -7px; top: 6px; width: 12px;
  height: 12px; border-radius: 50%; background: #0f6e6e;}
.frr-steps small {color: #5d6a6a; display: block; font-size: .9rem; line-height: 1.45;}
</style>
"""


def why_referred(result: dict) -> list[str]:
    """The reasons for sending a photo to a specialist, without technical words."""
    if result["site_status_before"] == "hold":
        return ["The AI is paused because recent photos looked unusual. A person has to review "
                "that first."]
    reasons = [QUALITY.get(issue, issue) for issue in result["quality_issues"]]
    if result["unfamiliar"]:
        reasons.append(
            "This photo looks different from the eye photos the AI has learned from. Please check "
            "that it shows the back of the eye."
        )
    return reasons or ["The AI was not sure enough about this photo to give a grade."]


def sureness(confidence: float) -> str:
    return "more than 99%" if confidence > 0.99 else f"{confidence:.0%}"


def result_card(result: dict) -> str:
    grade = result["prediction"]
    if result["wrong_colours"]:
        return (
            "<div class='frr-card frr-refer'><p class='frr-tag'>Please check your photo</p>"
            "<h2>This does not look like the back of an eye</h2><p>The AI can only check retinal "
            "photos, which are taken with a special eye camera. Its answer for this photo is not "
            "shown, because it would mean nothing.</p></div>"
        )
    if result["decision"] != "AI_PREDICTION":
        reasons = " ".join(why_referred(result))
        urgent = (
            "<p class='frr-urgent'>Please don't wait: at least one check saw possible signs of "
            "severe disease.</p>" if result["priority"] == "high" else ""
        )
        poor = result["quality_issues"] or result["unfamiliar"]
        advice = " Try a clearer photo, or ask an eye specialist." if poor else ""
        title = "The AI could not check this photo properly" if poor else (
            "An eye specialist should look at this photo")
        return (
            "<div class='frr-card frr-refer'><p class='frr-tag'>Needs a specialist</p>"
            f"<h2>{title}</h2>"
            f"<p>{html.escape(reasons + advice)}</p>{urgent}</div>"
        )
    scale = "".join(
        f"<div class='on'><i style='background:{SCALE_COLORS[n]}'></i>{name}</div>" if n == grade
        else f"<div><i></i>{name}</div>" for n, name in enumerate(SCALE)
    )
    look = "frr-ok" if grade < 2 else "frr-refer"
    return (
        f"<div class='frr-card {look}'><p class='frr-tag'>Result from the AI</p>"
        f"<h2>{HEADLINES[grade]}</h2><p>{MEANINGS[grade]}</p>"
        f"<p><b>How sure the AI is:</b> {sureness(result['confidence'])}</p>"
        f"<div class='frr-scale'>{scale}</div></div>"
    )


def past_mistakes(final: dict) -> str:
    """How often accepted answers were wrong in the final test, in one sentence."""
    loop = final.get("loop") or {}
    known, other = (
        loop.get(name, {}).get("loop", {}).get("selective_risk")
        for name in ("internal_test", "site_D")
    )
    if known is None:
        return ""
    text = f"In tests, about {100 * known:.0f} of 100 accepted answers had the wrong grade"
    if other is not None:
        text += f", and about {100 * other:.0f} of 100 for photos from a different source"
    return text + "."


def step_list(result: dict) -> str:
    items = "".join(
        f"<li><b>{html.escape(STEPS.get(step['title'], step['title']))}</b>"
        f"<small>{html.escape(step['detail'])}</small></li>"
        for step in result["steps"]
    )
    return f"<ol class='frr-steps'>{items}</ol>"


def _picture(data: str) -> bytes:
    return base64.b64decode(data)


def _choose(name: str, data: bytes, known_grade: int | None = None) -> None:
    st.session_state.photo = {"name": name, "data": data, "known_grade": known_grade}


def _start_again() -> None:
    st.session_state.pop("photo", None)
    st.session_state.upload_number = st.session_state.get("upload_number", 0) + 1


def _ask_for_photo(samples: list) -> None:
    upload = st.file_uploader(
        "Add a photo of the back of the eye", type=["jpg", "jpeg", "png"],
        key=f"upload_{st.session_state.get('upload_number', 0)}",
    )
    if upload:
        _choose(upload.name, upload.getvalue())
        st.rerun()
    if samples:
        st.write("**No photo at hand? Try one of these.**")
        for number, (column, (path, grade)) in enumerate(
            zip(st.columns(len(samples)), samples), 1
        ):
            column.image(str(path), width="stretch")
            column.button(
                f"Try sample {number}", key=f"sample_{number}", width="stretch",
                on_click=_choose, args=(f"Sample {number}", path.read_bytes(), grade),
            )


def _show(result: dict, photo: dict, final: dict, disclaimer: str) -> None:
    st.html(result_card(result))
    if result["wrong_colours"]:
        st.image(_picture(result["images"]["original"]), caption="The photo", width=320)
        st.button("Try another photo", type="primary", on_click=_start_again)
        return
    accepted = result["decision"] == "AI_PREDICTION"
    st.html(f"<p class='frr-note'>{disclaimer} {past_mistakes(final) if accepted else ''}</p>")
    left, right = st.columns(2)
    left.image(_picture(result["images"]["original"]), caption="The photo", width="stretch")
    right.image(
        _picture(result["images"]["heatmap"]), width="stretch",
        caption="Where the AI looked most (a rough hint)",
    )
    if photo["known_grade"] is not None:
        st.write(f"This is a sample. Its label in the dataset is "
                 f"**{CLASS_NAMES[photo['known_grade']]}**.")
    st.button("Check another photo", type="primary", on_click=_start_again)
    with st.expander("See how the AI decided"):
        st.html(step_list(result))
        if result["images"]["enhanced"]:
            st.image(_picture(result["images"]["enhanced"]), width=260,
                     caption="After correcting colours and sharpness")
    with st.expander("Numbers for specialists"):
        if not accepted:
            st.write(f"The AI's best guess, not to be relied on: {result['class_name']} "
                     f"({result['confidence']:.1%}).")
        for name, share in zip(CLASS_NAMES, result["probabilities"]):
            st.progress(share, f"{name}: {share:.1%}")


def home_page(service, samples: list, disclaimer: str) -> None:
    """service() returns the backend. samples holds (path, true grade) pairs."""
    st.html(STYLE)
    photo = st.session_state.get("photo")
    introduction = "" if photo else (
        "<p>Add a photo of the back of the eye. The AI looks for signs of diabetic retinopathy, "
        "and tells you when a specialist should decide instead.</p>"
    )
    st.html(f"<div class='frr-top'><h1>Eye photo check</h1>{introduction}</div>")
    if not photo:
        _ask_for_photo(samples)
        st.html(f"<p class='frr-note'>{disclaimer}</p>")
        return
    # Streamlit runs this page again after every click, but a photo is examined only once.
    key = hashlib.sha256(photo["data"]).hexdigest()
    if st.session_state.get("examined", {}).get("key") != key:
        with st.spinner("Looking at the photo"):
            try:
                result = service().examine(photo["data"], "A")
            except Exception as error:
                st.error(f"This file could not be checked. {error}. Please try another photo.")
                st.button("Try another photo", type="primary", on_click=_start_again)
                return
        st.session_state.examined = {"key": key, "result": result}
    if "final_results" not in st.session_state:
        st.session_state.final_results = service().training()["final"]
    _show(st.session_state.examined["result"], photo, st.session_state.final_results, disclaimer)
