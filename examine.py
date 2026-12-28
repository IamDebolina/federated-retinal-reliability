"""Put in pictures, get the output:  python examine.py photo.jpg --site A --html result.html"""

import argparse
import html
from pathlib import Path

from api.service import SITES, GradingService
from common.config import CLASS_NAMES, load_config
from preprocessing.image_cleaning import ImageRejected

COLOURS = {"ok": "#0aac23", "problem": "#fbb315", "action": "#257de0", "final": "#191919"}


def render(name: str, result: dict) -> str:
    """One picture as HTML: the output first, then every step of the agents."""
    accepted = result["decision"] == "AI_PREDICTION"
    title = f"Grade {result['prediction']}: {result['class_name']}"
    headline = f"Accepted. {title}" if accepted else f"Send to a clinician. Best guess: {title}"
    steps = "".join(
        f"<li style='border-left:4px solid {COLOURS[s['outcome']]};padding:4px 12px;margin:8px 0'>"
        f"<b>{number}. {html.escape(s['title'])}</b> ({html.escape(s['agent'])})<br>"
        f"{html.escape(s['detail'])}</li>"
        for number, s in enumerate(result["steps"], 1)
    )
    captions = {"original": "Your picture", "enhanced": "Enhanced", "heatmap": "Where it looked"}
    pictures = "".join(
        f"<figure style='margin:0'><img width='200' src='data:image/jpeg;base64,{data}' "
        f"alt='{captions[key]}'><figcaption>{captions[key]}</figcaption></figure>"
        for key, data in result["images"].items() if data
    )
    return (
        "<section style='font:15px/1.5 system-ui,sans-serif;color:#191919;background:#fff;"
        "border:1px solid #e4e4e4;border-radius:10px;padding:16px 20px;margin:16px 0'>"
        f"<div style='color:#666'>{html.escape(name)}</div>"
        f"<h2 style='margin:4px 0'>{html.escape(headline)}</h2>"
        f"<p>Confidence {result['confidence']:.1%}. {html.escape('; '.join(result['reasons']))}."
        f"<br><i>{html.escape(result['disclaimer'])}</i></p>"
        f"<div style='display:flex;gap:12px;flex-wrap:wrap'>{pictures}</div>"
        f"<h3>What the agents did</h3><ol style='list-style:none;padding:0'>{steps}</ol></section>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pictures", nargs="+", type=Path)
    parser.add_argument("--site", choices=SITES, default="A")
    parser.add_argument("--html", type=Path, help="also save the result as a page")
    options = parser.parse_args()
    service, sections = GradingService(load_config()), []
    for path in options.pictures:
        try:
            result = service.examine(path.read_bytes(), options.site)
        except ImageRejected as error:
            print(f"{path.name}: {error}")
            sections.append(f"<p>{html.escape(path.name)}: {html.escape(str(error))}</p>")
            continue
        print(f"\n{path.name}")
        for number, step in enumerate(result["steps"], 1):
            print(f"  {number}. {step['agent']}: {step['title']}. {step['detail']}")
        print(f"  OUTPUT: {result['decision']}, {CLASS_NAMES[result['prediction']]}")
        sections.append(render(path.name, result))
    if options.html:
        options.html.write_text("<meta charset='utf-8'>" + "".join(sections), encoding="utf-8")


if __name__ == "__main__":
    main()
