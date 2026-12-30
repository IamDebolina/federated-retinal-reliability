"""Make the Google Drive folder simple:  python tidy.py <folder>  (add --yes to remove)

First it only lists what it would remove. Files are removed only for a run that has finished, and
only files on the short list below. Everything the report, the figures notebook, the picture
upload and a later rerun need is kept. The results are also copied to one easy folder.
"""

import argparse
import shutil
from pathlib import Path

PROFILES = ("quick", "full")
TRAINING = ("baseline", "fedavg", "fedprox")
# What is not needed after a run has finished, and why.
UNNEEDED = {
    **{f"{name}/last.pt": "only for resuming training, which is finished" for name in TRAINING},
    "mlflow.db": "training curves that are also in the report",
    "examined.html": "the last examined pictures, made again each time",
    "prepared_images.partial": "left over from an interrupted save",
}
RESULTS = {
    "report.html": "report.html",
    "paper": "figures and tables",
    "research_figures": "research paper figures",
    "sample_images": "sample pictures",
}
README = """START HERE

Results (quick) and Results (full)
    Copies of everything you need to read or show. Open report.html first.
    "quick" is the first, preliminary run. "full" uses all the images.

quick and full
    Working files: the trained models, the prepared images and the saved numbers.
    The notebooks and the picture upload need them, so do not rename or delete them.
"""


def is_finished(run: Path) -> bool:
    markers = [run / "done" / name for name in (*TRAINING, "evaluate", "report")]
    results = [run / "report.html", run / "evaluation" / "final.json"]
    models = [run / name / "best.pt" for name in TRAINING]
    return all(path.is_file() for path in (*markers, *results, *models))


def plan(root: Path) -> list[tuple[Path, str]]:
    """The files that can go, with the reason. Nothing is changed."""
    found = []
    for run in (root / name for name in PROFILES):
        if not is_finished(run):
            continue
        found += [(run / name, why) for name, why in UNNEEDED.items() if (run / name).is_file()]
        found += [(path, "left over from an interrupted save")
                  for path in sorted(run.rglob("*.tmp")) if path.is_file()]
    return found


def show(root: Path) -> list[tuple[Path, str]]:
    for name in PROFILES:
        if (root / name).is_dir() and not is_finished(root / name):
            print(f"The {name} run has not finished, so nothing in it will be touched.")
    files = plan(root)
    if not files:
        print("There is nothing to remove.")
        return files
    print("These files are not needed any more:")
    for path, why in files:
        print(f"  {path.relative_to(root)}  ({path.stat().st_size / 1e6:.1f} MB): {why}")
    print(f"Together: {sum(path.stat().st_size for path, _ in files) / 1e6:.0f} MB")
    return files


def collect_results(root: Path) -> None:
    """Copy the results of finished runs into folders that are easy to find."""
    for name in PROFILES:
        run, target = root / name, root / f"Results ({name})"
        if not is_finished(run):
            continue
        target.mkdir(exist_ok=True)
        for source, title in RESULTS.items():
            if (run / source).is_dir():
                shutil.copytree(run / source, target / title, dirs_exist_ok=True)
            elif (run / source).is_file():
                shutil.copyfile(run / source, target / title)
        print(f"Results copied to '{target.name}'")
    (root / "START HERE.txt").write_text(README, encoding="utf-8")


def remove(files: list[tuple[Path, str]]) -> None:
    for path, _ in files:
        path.unlink(missing_ok=True)
    print(f"Removed {len(files)} files")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--yes", action="store_true", help="remove the listed files")
    options = parser.parse_args()
    files = show(options.folder)
    if options.yes:
        collect_results(options.folder)
        remove(files)


if __name__ == "__main__":
    main()
