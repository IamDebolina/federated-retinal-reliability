"""FedProx: FedAvg plus a penalty that stops each site drifting far from the global model.

The server sends the penalty strength (mu); models/train.py applies it on the client.
"""

from flwr.serverapp.strategy import FedProx

from common.config import TRAIN_SITES, Config
from federated.strategy import CheckpointMixin


class CheckpointedFedProx(CheckpointMixin, FedProx):
    pass


def make_fedprox(config: Config) -> CheckpointedFedProx:
    n = len(TRAIN_SITES)
    return CheckpointedFedProx(
        min_train_nodes=n, min_evaluate_nodes=n, min_available_nodes=n,
        proximal_mu=config.proximal_mu,
    )
