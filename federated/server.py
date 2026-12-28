"""The federated server: runs the rounds with Flower's simulation engine."""

import os

# Flower reads this when it is imported, so it must be set first.
os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")

import torch  # noqa: E402
from flwr.app import ArrayRecord, Context  # noqa: E402
from flwr.serverapp import Grid, ServerApp  # noqa: E402
from flwr.simulation import run_simulation  # noqa: E402

from common.config import REPO_ROOT, TRAIN_SITES, Config  # noqa: E402
from common.io import load_json, load_torch  # noqa: E402
from federated.client import make_client_app  # noqa: E402
from federated.fedavg import make_fedavg  # noqa: E402
from federated.fedprox import make_fedprox  # noqa: E402
from models.efficientnet import build_model, cpu_state  # noqa: E402
from models.train import class_weights  # noqa: E402

STRATEGIES = {"fedavg": make_fedavg, "fedprox": make_fedprox}


def train_federated(config: Config, name: str) -> dict:
    """Run (or resume) one strategy and return its best validation round."""
    folder = config.path(name, "last.pt").parent
    finished = 0
    if (folder / "last.pt").exists():
        saved = load_torch(folder / "last.pt")
        state, finished = saved["state"], saved["round"]
        print(f"Resuming {name} after round {finished}")
    else:
        # Both strategies start from the same weights, so the comparison is fair.
        torch.manual_seed(config.seed)
        state = cpu_state(build_model(config.pretrained))

    if finished < config.rounds:
        _simulate(config, name, folder, state, finished)
    history = load_json(folder / "history.json", [])
    if len(history) != config.rounds:
        raise RuntimeError(f"{name} stopped after {len(history)} of {config.rounds} rounds")
    return max(history, key=lambda row: row["qwk"])


def _simulate(config: Config, name: str, folder, state: dict, finished: int) -> None:
    server = ServerApp()

    @server.main()
    def main(grid: Grid, context: Context) -> None:
        strategy = STRATEGIES[name](config)
        strategy.setup(name, folder, config, finished)
        strategy.start(grid, ArrayRecord(state), num_rounds=config.rounds - finished)

    # Ray starts the clients in new processes, which must be able to import this project.
    paths = [str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in paths if p)
    os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")
    cpus, gpus = os.cpu_count() or 1, int(torch.cuda.is_available())
    # Each client takes the whole machine, so the sites train one after another.
    backend = {
        "init_args": {"num_cpus": cpus, "num_gpus": gpus, "include_dashboard": False},
        "client_resources": {"num_cpus": cpus, "num_gpus": float(gpus)},
    }
    run_simulation(
        server_app=server,
        client_app=make_client_app(config, class_weights(config).tolist()),
        num_supernodes=len(TRAIN_SITES),
        backend_config=backend,
    )
