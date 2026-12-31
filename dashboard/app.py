"""Streamlit dashboard:  streamlit run dashboard/app.py"""

import base64
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import CLASS_NAMES, DISCLAIMER, load_config  # noqa: E402
from dashboard.backend import make_backend  # noqa: E402
from dashboard.home import home_page  # noqa: E402

SITES = ["A", "B", "C", "D"]
NAMES = {"fedavg": "FedAvg", "fedprox": "FedProx", "baseline": "Central baseline"}
COLORS = alt.Scale(domain=["FedAvg", "FedProx"], range=["#257de0", "#f47230"])
STATUS = {"normal": "✅ Normal", "watch": "⚠️ Watch", "hold": "⛔ On hold"}
ICONS = {"ok": "✅", "problem": "⚠️", "action": "🔧", "final": "🏁"}
TOOLS = {"enhance": "enhance", "views": "8 angles", "second_opinion": "second model"}
SEVERITY = {
    "none": "✅ None", "warning": "⚠️ Warning", "critical": "⛔ Critical",
    "insufficient_data": "ℹ️ Too few images",
}



@st.cache_resource(show_spinner="Loading the model")
def backend():
    return make_backend()


def attempt(action, *arguments):
    """Run an action and show its error on the page instead of a traceback."""
    try:
        return action(*arguments)
    except Exception as error:
        st.error(str(error))
        return None


def percent(value) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def sample_pictures() -> dict[str, Path]:
    folder = load_config().output_dir / "sample_images"
    return {p.stem.replace("_", " "): p for p in sorted(folder.glob("*.jpg"))}


def show_result(result: dict) -> None:
    """The output first, then the path that led to it."""
    accepted = result["decision"] == "AI_PREDICTION"
    left, right = st.columns([3, 2])
    with left:
        if accepted:
            st.success(f"### Accepted. Grade {result['prediction']}: {result['class_name']}")
        else:
            st.warning("### Send to a clinician")
        first, second = st.columns(2)
        first.metric("Confidence", percent(result["confidence"]))
        second.metric("Extra tools used", len(result["tools_used"]))
        st.write(f"**Why:** {'; '.join(result['reasons'])}.")
        if not accepted:
            st.write(f"The AI's best guess, not to be relied on: {result['class_name']}.")
        if result["priority"] == "high":
            st.error("High priority: at least one opinion suggested severe disease.")
        st.caption(result["disclaimer"])
    with right:
        chart = pd.DataFrame({"Grade": CLASS_NAMES, "Probability": result["probabilities"]})
        st.altair_chart(
            alt.Chart(chart, height=190)
            .mark_bar(color="#257de0", height=18, cornerRadiusEnd=4)
            .encode(
                x=alt.X("Probability", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                y=alt.Y("Grade", sort=None, title=None, axis=alt.Axis(labelOverlap=False)),
                tooltip=["Grade", alt.Tooltip("Probability", format=".1%")],
            ),
            width="stretch",
        )

    st.subheader("What the agents did")
    for number, step in enumerate(result["steps"], 1):
        with st.container(border=True):
            st.markdown(f"{ICONS[step['outcome']]} **{number}. {step['title']}** · {step['agent']}")
            st.write(step["detail"])

    st.subheader("What the model saw")
    pictures = [("original", "Your picture, cropped"), ("enhanced", "After the enhancement tool"),
                ("heatmap", "Where the model looked (a rough hint, not a lesion map)")]
    for column, (name, caption) in zip(st.columns(3), pictures):
        if result["images"][name]:
            column.image(base64.b64decode(result["images"][name]), caption=caption, width="stretch")


def home() -> None:
    chosen = {}
    for path in sorted((load_config().output_dir / "sample_images").glob("site_*.jpg")):
        grade = path.stem.split("true_grade_")[-1]
        if grade.isdigit():  # the changed camera copies end in other words
            chosen.setdefault(int(grade), path)
    samples = [(chosen[grade], grade) for grade in (0, 2, 4, 3, 1) if grade in chosen][:3]
    home_page(backend, samples, "For research and learning only. This is not a diagnosis.")


def examine_page() -> None:
    st.header("Examine several pictures")
    st.write("Choose the hospital site and one or more photos, and see every step in detail.")
    samples = sample_pictures()
    left, right = st.columns([3, 1])
    source = left.radio("Picture from", ["My files", "Samples"], horizontal=True) if samples else (
        "My files"
    )
    if source == "Samples":
        names = left.multiselect("Sample pictures", list(samples), default=list(samples)[:1])
        pictures = [(name, samples[name]) for name in names]
    else:
        uploads = left.file_uploader(
            "Retinal pictures", type=["jpg", "jpeg", "png"], accept_multiple_files=True
        )
        pictures = [(upload.name, upload) for upload in uploads]
    site = right.selectbox("Hospital site", SITES, help="Each site has its own policy and status.")
    if st.button("Examine", type="primary", disabled=not pictures):
        results, bar = {}, st.progress(0.0, "The agents are working")
        for number, (name, picture) in enumerate(pictures, 1):
            data = picture.read_bytes() if isinstance(picture, Path) else picture.getvalue()
            result = attempt(backend().examine, data, site)
            if result:
                results[f"{number}. {name}"] = result
            bar.progress(number / len(pictures), f"Examined {number} of {len(pictures)}")
        bar.empty()
        st.session_state.results = results
    results = st.session_state.get("results")
    if not results:
        return
    st.divider()
    chosen = next(iter(results))
    if len(results) > 1:
        rows = [
            {"Picture": name, "Output": r["class_name"] if r["decision"] == "AI_PREDICTION"
             else "Send to a clinician", "Confidence": percent(r["confidence"]),
             "Tools used": ", ".join(TOOLS[t] for t in r["tools_used"]) or "none"}
            for name, r in results.items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        chosen = st.selectbox("Show the steps for", list(results))
    show_result(results[chosen])


def referral_page() -> None:
    st.header("Clinician queue")
    st.write("Pictures the agents did not want to decide on. Possible severe disease comes first.")
    rows = attempt(backend().referrals) or []
    if not rows:
        st.info("Nobody is waiting. Referred pictures appear here.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Priority": "🔴 High" if r["priority"] == "high" else "Routine",
                    "Time (UTC)": r["time"], "Site": r["site"],
                    "Best guess": CLASS_NAMES[r["prediction"]],
                    "Confidence": percent(r["confidence"]), "Why": "; ".join(r["reasons"]),
                }
                for r in rows
            ]
        ),
        hide_index=True, width="stretch",
    )


def policy_page() -> None:
    st.header("Policies")
    st.write("The limits the agents follow. A new one changes nothing until a person approves it.")
    policies = attempt(backend().policies) or []
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Version": p["version"], "Applies to": p["scope"], "Status": p["status"],
                    "Threshold": percent(p["confidence_threshold"]),
                    "Temperature": round(p["temperature"], 2),
                    "Meets error target": "Yes" if p["target_met"] else "No",
                    "Decided by": p["decided_by"], "Reason": p["reason"],
                }
                for p in policies
            ]
        ),
        hide_index=True, width="stretch",
    )
    for policy in (p for p in policies if p["status"] == "candidate"):
        with st.container(border=True):
            version = policy["version"]
            st.write(f"**Policy v{version} for Site {policy['scope']} awaits your decision**")
            check = policy["evidence"]["validation"]
            rows = {
                "Calibration error (ECE)": [f"{check[k]['ece']:.3f}" for k in ("before", "after")],
                "Accepted": [percent(check[k]["coverage"]) for k in ("before", "after")],
                "Error if accepted": [
                    percent(check[k]["selective_risk"]) for k in ("before", "after")
                ],
            }
            st.table(pd.DataFrame(rows, index=["Current policy", f"Policy v{version}"]).T)
            person = st.text_input("Your name", key=f"person_{version}")
            yes, no, _ = st.columns([1, 1, 4])
            for column, label, approve in ((yes, "Approve", True), (no, "Reject", False)):
                if column.button(label, key=f"{label}_{version}", disabled=not person.strip()):
                    if attempt(backend().decide_policy, version, approve, person):
                        st.rerun()


def training_page() -> None:
    st.header("Training and results")
    data = attempt(backend().training)
    if not data:
        return
    if data["profile"] != "full":
        st.warning(f"Results from the '{data['profile']}' profile. Do not report them as final.")
    sites = [
        {"Site": s, "Images": v["images"], **dict(zip(CLASS_NAMES, v["grades"]))}
        for s, v in sorted(data["data"]["sites"].items())
    ]
    st.subheader("Simulated sites")
    st.dataframe(pd.DataFrame(sites), hide_index=True, width="stretch")

    rows = [
        {
            "Method": NAMES[name], "Round": row["round"], "Validation QWK": row["qwk"],
            "Distance from global model": pd.DataFrame(row["sites"]).T["drift_from_global"].mean(),
        }
        for name in ("fedavg", "fedprox") for row in data["history"][name]
    ]
    if rows:
        columns = st.columns(2)
        for column, measure in zip(columns, ("Validation QWK", "Distance from global model")):
            column.subheader(measure)
            column.altair_chart(
                alt.Chart(pd.DataFrame(rows)).mark_line(point=alt.OverlayMarkDef(size=60)).encode(
                    x=alt.X("Round:Q", axis=alt.Axis(tickMinStep=1, format="d")),
                    y=alt.Y(f"{measure}:Q", title=None),
                    color=alt.Color(
                        "Method", scale=COLORS, legend=alt.Legend(orient="top", title=None)
                    ),
                    tooltip=["Method", "Round", alt.Tooltip(measure, format=".3f")],
                ),
                width="stretch",
            )
    st.subheader("Final test")
    tests = [
        {
            "Model": NAMES[name] + (" (selected)" if name == data["selection"]["selected"] else ""),
            "Tested on": label, "Images": sets[key]["n"], "QWK": round(sets[key]["qwk"], 3),
            "Macro-F1": round(sets[key]["macro_f1"], 3), "Accuracy": percent(sets[key]["accuracy"]),
        }
        for name, sets in data["final"]["models"].items()
        for key, label in (("internal_test", "Sites A, B, C"), ("site_D", "Site D (held out)"))
    ]
    st.dataframe(pd.DataFrame(tests), hide_index=True, width="stretch")


    loop = data["final"].get("loop")
    if loop:
        st.subheader("Does the agentic loop help?")
        rows = [
            {
                "Tested on": label, "Way of working": name,
                "Handled by the AI": percent(loop[key][arm]["coverage"]),
                "Error if used": percent(loop[key][arm]["selective_risk"]),
            }
            for key, label in (("internal_test", "Sites A, B, C"), ("site_D", "Site D (held out)"))
            for arm, name in (("no_loop", "One look"), ("loop", "Agentic loop"))
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def monitoring_page() -> None:
    st.header("Audit monitoring")
    data = attempt(backend().monitoring)
    if not data:
        return
    for column, site in zip(st.columns(4), SITES):
        column.metric(f"Site {site}", STATUS[data["statuses"][site]])
    held = [site for site in SITES if data["statuses"][site] == "hold"]
    if held:
        st.error(f"On hold: Site {', '.join(held)}. Every case there goes to a clinician.")
        with st.expander("Lift a hold without a new policy"):
            site = st.selectbox("Site on hold", held)
            person = st.text_input("Your name", key="release_person")
            if st.button("Lift the hold", disabled=not person.strip()):
                if attempt(backend().release_hold, site, person):
                    st.rerun()

    st.subheader("Drift reports")
    left, right = st.columns([1, 3])
    site = left.selectbox("Check recent uploads from", SITES)
    if left.button("Run drift check"):
        report = attempt(backend().check_drift, site)
        if report:
            right.info(
                f"Site {site}: {SEVERITY[report['severity']]} ({report['n']} images). "
                "Drift means the images changed. Only labelled images can show lost accuracy."
            )
            data = attempt(backend().monitoring) or data
    reports = data["reports"]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Report": r["name"].replace("_", " "), "Site": r["site"], "Images": r["n"],
                    "Drift": SEVERITY[r["severity"]],
                    "Mean confidence": percent(r.get("mean_confidence")),
                    "Accepted": percent(r.get("acceptance_rate")),
                }
                for r in reports
            ]
        ),
        hide_index=True, width="stretch",
    )
    detailed = {r["name"].replace("_", " "): r for r in reports if r["features"]}
    if detailed:
        chosen = st.selectbox("Show details of", list(detailed))
        table = pd.DataFrame(detailed[chosen]["features"])
        st.dataframe(
            table.assign(drifted=table["drifted"].map({True: "⚠️ Yes", False: "No"})).round(4),
            hide_index=True, width="stretch",
        )

    st.subheader("Calibration")
    calibration = data["calibration"]
    st.dataframe(
        pd.DataFrame(
            {
                "Measure": ["ECE", "Brier score", "NLL"],
                "Before": [round(calibration["before"][k], 3) for k in ("ece", "brier", "nll")],
                "After": [round(calibration["after"][k], 3) for k in ("ece", "brier", "nll")],
            }
        ),
        hide_index=True,
    )

    st.subheader("Event log")
    events = attempt(backend().events) or []
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Time (UTC)": e["time"], "Event": e["kind"].replace("_", " "),
                    "Site": e.get("site", ""), "Result": e.get("action") or e.get("status", ""),
                    "Details": "; ".join(e.get("reasons", [])) or e.get("text", ""),
                }
                for e in events
            ]
        ),
        hide_index=True, width="stretch",
    )


# The first page is narrow and calm. The others need room for tables, and open the menu.
st.set_page_config(page_title="Eye photo check", page_icon=":material/visibility:",
                   layout="centered", initial_sidebar_state="collapsed")

try:
    backend()
except FileNotFoundError as error:
    st.error(f"The AI is not trained yet, so it cannot examine pictures. {error}")
    st.stop()

first = st.Page(home, title="Eye photo check", icon=":material/visibility:", default=True)
page = st.navigation(
    {
        "": [first],
        "For specialists": [
            st.Page(examine_page, title="Several pictures", icon=":material/photo_library:"),
            st.Page(referral_page, title="Clinician queue", icon=":material/stethoscope:"),
        ],
        "About the project": [
            st.Page(training_page, title="Training and results", icon=":material/bar_chart:"),
            st.Page(monitoring_page, title="Monitoring", icon=":material/monitoring:"),
            st.Page(policy_page, title="Policies", icon=":material/rule:"),
        ],
    }
)
if page != first:
    st.set_page_config(layout="wide")
    st.sidebar.caption(DISCLAIMER)
page.run()
