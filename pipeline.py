"""Run the project one stage at a time:  python pipeline.py <stage>

Finished stages are skipped, so running everything again continues where it stopped.
"""

import argparse
import shutil
import time
import zipfile

from common.config import HELD_OUT_SITE, Config, load_config
from common.io import load_json, load_torch, save_json


def prepare(config: Config) -> None:
    """Phase 1: download, clean and divide the images."""
    from preprocessing import dataset_split, download

    summary = config.data_dir / "summary.json"
    archive = config.path("prepared_images.tar")
    if not summary.exists() and archive.exists():
        print("Restoring the prepared images saved earlier")
        if not dataset_split.unpack(config, archive):
            print("That saved copy is incomplete, so the images are prepared again")
            archive.unlink()
    if not summary.exists():
        eyepacs = download.download_eyepacs(config)
        aptos = download.download_aptos(config)
        dataset_split.build_sites(eyepacs, aptos, config)
    if HELD_OUT_SITE in dataset_split.sites_with_one_grade(load_json(summary)):
        # The first version of this code read placeholder labels for Site D.
        print("Site D was prepared with the wrong labels. Making only Site D again")
        for stage in ("evaluate", "limits", "report"):
            forget(config, stage)
        dataset_split.rebuild_held_out(download.download_aptos(config), config)
    dataset_split.check_grades(load_json(summary))
    if not archive.exists() or dataset_split.packed_summary(archive) != load_json(summary):
        print("Saving the prepared images")
        dataset_split.pack(config, archive)
    if shutil.disk_usage(config.data_dir).free < 15e9:
        # The prepared images are saved, so the raw downloads are no longer needed.
        print("Removing the raw downloads to free disk space")
        for name in ("eyepacs", "aptos"):
            shutil.rmtree(config.raw_dir / name, ignore_errors=True)
    result = load_json(summary)
    save_json(config.path("data_summary.json"), result)
    for site, row in sorted(result["sites"].items()):
        print(f"Site {site}: {row['images']} images, per grade {row['grades']}")
    print("Every site has images of several grades, as it should")


def baseline(config: Config) -> None:
    """Phase 2: the central EfficientNet-B0."""
    from models.train import train_baseline

    print(f"Best validation QWK: {train_baseline(config)['qwk']:.3f}")


def fedavg(config: Config) -> None:
    """Phase 3: federated training with FedAvg."""
    from federated.server import train_federated

    print(f"Best validation QWK: {train_federated(config, 'fedavg')['qwk']:.3f}")


def fedprox(config: Config) -> None:
    """Phase 3: federated training with FedProx."""
    from federated.server import train_federated

    print(f"Best validation QWK: {train_federated(config, 'fedprox')['qwk']:.3f}")


def reliability(config: Config) -> None:
    """Phases 4 and 5: calibration and abstention."""
    from experiments.stages import run_reliability

    result = run_reliability(config)
    print(
        f"Temperature {result['temperature']:.2f}, ECE {result['before']['ece']:.3f} to "
        f"{result['after']['ece']:.3f}, threshold {result['threshold']['threshold']:.1%}"
    )


def agent(config: Config) -> None:
    """The agentic loop: add the second model and choose the loop's limits."""
    from experiments.stages import run_agent

    result = run_agent(config)
    for name in ("without_loop", "with_loop"):
        row = result[name]
        risk = "n/a" if row["selective_risk"] is None else f"{row['selective_risk']:.1%}"
        print(f"{name.replace('_', ' ')}: {row['coverage']:.1%} handled by the AI, error {risk}")


def monitor(config: Config) -> None:
    """Phases 6 and 7: orchestrator, drift monitoring and recalibration proposal."""
    from experiments.stages import run_monitoring

    run_monitoring(config)


def evaluate(config: Config) -> None:
    """Final test on the internal test split and on held-out Site D."""
    from experiments.stages import run_final_evaluation

    result = run_final_evaluation(config)
    for name, sets in result["models"].items():
        print(f"{name}: test QWK {sets['internal_test']['qwk']:.3f}, "
              f"Site D QWK {sets['site_D']['qwk']:.3f}")


def limits(config: Config) -> None:
    """The same tests with other error limits, to compare with the main one."""
    from experiments.limits import run_limits

    for row in run_limits(config)["limits"]:
        loop = row["loop"]["internal_test"]["loop"]
        risk = "" if loop["selective_risk"] is None else f", error {loop['selective_risk']:.1%}"
        met = f"{loop['coverage']:.1%} handled by the AI{risk}" if row["loop_met"] else (
            "not reachable, so every image is referred")
        print(f"Limit {row['limit']:.0%}{' (main)' if row['main'] else ''}: {met}")


def report(config: Config) -> None:
    """Paper figures and tables, report.html, MLflow log and the dashboard bundle."""
    from experiments.experiment_tracking import log_to_mlflow
    from experiments.report import save_samples, write_bundle, write_report

    print(f"Report: {write_report(config)}")
    print(f"Figures and tables for a paper: {config.path('paper')}")
    log_to_mlflow(config)
    save_samples(config)
    print(f"Dashboard bundle: {write_bundle(config)}")


STAGES = {
    f.__name__: f
    for f in (
        prepare, baseline, fedavg, fedprox, reliability, agent, monitor, evaluate, limits, report,
    )
}
# Raise a number when a stage changes, so that older saved results are made again.
# 3 for the last two: anything older may have been made with the wrong Site D labels.
VERSIONS = {"monitor": 2, "evaluate": 3, "report": 4}
TRAINING = ("baseline", "fedavg", "fedprox")
# When a stage runs again, the results made from its old output must be made again too.
USED_BY = {
    "baseline": ("evaluate", "limits", "report"),
    "fedavg": ("reliability", "agent", "monitor", "evaluate", "limits", "report"),
    "fedprox": ("reliability", "agent", "monitor", "evaluate", "limits", "report"),
    "reliability": ("agent", "monitor", "evaluate", "limits", "report"),
    "agent": ("monitor", "evaluate", "limits", "report"),
    "monitor": ("evaluate", "limits", "report"),
    "evaluate": ("limits", "report"),
    "limits": ("report",),
}
OUTPUT_FOLDERS = {
    "baseline": ["baseline"], "fedavg": ["fedavg"], "fedprox": ["fedprox"],
    "reliability": ["reliability"], "monitor": ["monitoring"], "evaluate": ["evaluation"],
    "limits": ["limits"], "report": ["paper"],
}


def redo(config: Config, stage: str) -> None:
    """Forget a stage and every later one, because later results depend on it."""
    names = list(STAGES)
    for name in names[names.index(stage):]:
        forget(config, name)


def forget(config: Config, stage: str) -> None:
    config.path("done", stage).unlink(missing_ok=True)
    for folder in OUTPUT_FOLDERS.get(stage, []):
        shutil.rmtree(config.output_dir / folder, ignore_errors=True)


# Files a finished stage must have left behind, because later stages read them.
NEEDED = {
    "reliability": (
        "final_model.pt", "selection.json", "reliability/calibration.json",
        "reliability/novelty.npz", "reliability/policies/policy_v1.json",
        "reliability/policies/reference_v1.csv",
    ),
    "agent": ("peer_model.pt", "reliability/loop.json", "reliability/policies/loop_v1.json"),
    "monitor": ("monitoring/summary.json",),
    "evaluate": ("evaluation/final.json",),
    "limits": ("evaluation/limits.json",),
    "report": ("report.html", "dashboard_bundle.zip"),
}


def files_are_missing(config: Config, stage: str) -> bool:
    files = [config.output_dir / name for name in NEEDED.get(stage, ())]
    return not all(file.exists() and file.stat().st_size > 0 for file in files)


def training_is_damaged(config: Config, stage: str, finished: bool) -> bool:
    """True when Google Drive lost part of a training run, which a closed runtime can cause."""
    folder = config.output_dir / stage
    checkpoint = folder / "last.pt"
    if not checkpoint.exists() and not finished:
        return False
    try:
        if not checkpoint.exists():  # tidy.py removes it once training has finished
            planned = config.baseline_epochs if stage == "baseline" else config.rounds
            complete = len(load_json(folder / "history.json")) >= planned
            return not (complete and zipfile.is_zipfile(folder / "best.pt"))
        # A model file that was cut short is no longer a complete zip archive.
        if not all(zipfile.is_zipfile(folder / name) for name in ("last.pt", "best.pt")):
            return True
        saved = load_torch(checkpoint)
        steps = saved.get("round", saved.get("epoch"))
        return len(load_json(folder / "history.json")) < steps
    except (OSError, ValueError, RuntimeError):
        return True


def is_finished(config: Config, stage: str) -> bool:
    marker = config.path("done", stage)
    if not marker.exists():
        return False
    if marker.read_text().replace("done", "1") != str(VERSIONS.get(stage, 1)):
        return False
    if stage in TRAINING:
        return not training_is_damaged(config, stage, True)
    return not files_are_missing(config, stage)


def finish_earlier_steps(config: Config, name: str) -> None:
    """Make a stage safe to run on its own, for example on a new Colab machine.

    The images may still be only in Google Drive, and a model may be only partly trained.
    """
    for earlier in STAGES:
        if name in USED_BY.get(earlier, ()) and not is_finished(config, earlier):
            print(f"[{name}] needs the unfinished step '{earlier}' first")
            run_stage(config, earlier)
    if name != "prepare" and not (config.data_dir / "summary.json").exists():
        print(f"[{name}] needs the prepared images first")
        run_stage(config, "prepare")


def run_stage(config: Config, name: str) -> None:
    marker = config.path("done", name)
    # The images live on the Colab machine, so check them again on every run.
    version = str(VERSIONS.get(name, 1))
    saved = marker.read_text().replace("done", "1") if marker.exists() else None
    if saved is not None and saved != version:
        print(f"[{name}] was made by an older version of the code")
        forget(config, name)
        saved = None
    if name in TRAINING:
        damaged = training_is_damaged(config, name, saved is not None)
    else:
        damaged = saved is not None and files_are_missing(config, name)
    if damaged:
        print(f"[{name}] some saved files are missing or incomplete, so it starts again")
        forget(config, name)
        saved = None
    if saved and name != "prepare":
        print(f"[{name}] already finished, skipping")
        return
    finish_earlier_steps(config, name)
    for later in USED_BY.get(name, ()):
        forget(config, later)
    start = time.time()
    print(f"[{name}] {STAGES[name].__doc__}", flush=True)
    STAGES[name](config)
    marker.write_text(version)
    print(f"[{name}] finished in {(time.time() - start) / 60:.1f} minutes", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "all"])
    parser.add_argument("--profile", help="quick, full or smoke (default: FRR_PROFILE or quick)")
    parser.add_argument("--redo", action="store_true", help="redo this stage and all later ones")
    options = parser.parse_args()
    config = load_config(options.profile)
    names = list(STAGES) if options.stage == "all" else [options.stage]
    if options.redo:
        redo(config, names[0])
    for name in names:
        run_stage(config, name)


if __name__ == "__main__":
    main()
