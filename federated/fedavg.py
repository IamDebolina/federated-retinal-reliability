"""FedAvg: average the site models, weighted by how many images each site trained on."""

from flwr.serverapp.strategy import FedAvg

from common.config import TRAIN_SITES, Config
from federated.strategy import CheckpointMixin


class CheckpointedFedAvg(CheckpointMixin, FedAvg):
    pass


def make_fedavg(config: Config) -> CheckpointedFedAvg:
    n = len(TRAIN_SITES)
    return CheckpointedFedAvg(min_train_nodes=n, min_evaluate_nodes=n, min_available_nodes=n)
