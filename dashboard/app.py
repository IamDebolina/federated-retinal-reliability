"""Streamlit dashboard:  streamlit run dashboard/app.py"""

import base64
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import CLASS_NAMES, DISCLAIMER  # noqa: E402
from dashboard.backend import make_backend  # noqa: E402

SITES = ["A", "B", "C", "D"]
NAMES = {"fedavg": "FedAvg", "fedprox": "FedProx", "baseline": "Central baseline"}
COLORS = alt.Scale(domain=["FedAvg", "FedProx"], range=["#257de0", "#f47230"])
STATUS = {"normal": "✅ Normal", "watch": "⚠️ Watch", "hold": "⛔ On hold"}
SEVERITY = {
    "none": "✅ None", "warning": "⚠️ Warning", "critical": "⛔ Critical",
    "insufficient_data": "ℹ️ Too few images",
}

st.set_page_config(page_title="Federated Retinal Reliability", page_icon="👁️", layout="wide")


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


def grading_page() -> None:
    st.header("Retinal grading")
    left, right = st.columns([1, 2])
    site = left.selectbox("Site", SITES, help="The site decides which policy and status apply.")
    upload = left.file_uploader("Retinal image", type=["jpg", "jpeg", "png"])
    if upload and left.button("Grade this image", type="primary"):
        st.session_state.result = attempt(backend().predict, upload.getvalue(), site)
    result = st.session_state.get("result")
    if not result:
        right.info("Upload a retinal photo and select **Grade this image**.")
        return
    left.image(base64.b64decode(result["preview_jpeg"]), caption="Image as the model sees it")
    with right:
        if result["decision"] == "AI_PREDICTION":
            st.success("**Accepted.** The prediction passed every reliability check.")
        else:
            st.warning("**Refer to a clinician.** The system is abstaining on this image.")
        first, second = st.columns(2)
        first.metric("Predicted grade", f"{result['prediction']}: {result['class_name']}")
        second.metric("Confidence", percent(result["confidence"]))
        st.caption(DISCLAIMER)
        chart = pd.DataFrame({"Grade": CLASS_NAMES, "Probability": result["probabilities"]})
        st.altair_chart(
            alt.Chart(chart).mark_bar(color="#257de0", height=18, cornerRadiusEnd=4).encode(
                x=alt.X("Probability", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                y=alt.Y("Grade", sort=None, title=None),
                tooltip=["Grade", alt.Tooltip("Probability", format=".1%")],
            ),
            width="stretch",
        )
        st.write("See the **Reliability** page for the reasons behind this decision.")


def reliability_page() -> None:
    st.header("Reliability")
    result = st.session_state.get("result")
    if result:
        st.subheader("Latest image")
        columns = st.columns(4)
        columns[0].metric("Confidence", percent(result["confidence"]))
        columns[1].metric("Threshold", percent(result["confidence_threshold"]))
        columns[2].metric("Disagreement", f"{result['disagreement']:.4f}")
        columns[3].metric("Novelty", f"{result['novelty']:.1f}", help="About 2 is typical.")
        decision = "Accepted" if result["decision"] == "AI_PREDICTION" else "Referred"
        st.write(f"**{decision}** at Site {result['site']}, policy v{result['policy_version']}:")
        st.markdown("\n".join(f"- {reason}" for reason in result["reasons"]))
    else:
        st.info("Grade an image first to see its reliability checks here.")

    st.subheader("Decision policies")
    st.write("A new policy changes nothing until a person approves it.")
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
    st.header("Federated training")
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


st.sidebar.title("Federated Retinal Reliability")
st.sidebar.warning(DISCLAIMER)
st.navigation(
    [
        st.Page(grading_page, title="Retinal grading", icon="👁️", default=True),
        st.Page(reliability_page, title="Reliability", icon="🎯"),
        st.Page(training_page, title="Federated training", icon="🏥"),
        st.Page(monitoring_page, title="Audit monitoring", icon="📈"),
    ]
).run()
