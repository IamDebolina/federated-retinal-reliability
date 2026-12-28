"""Behaviour shared by FedAvg and FedProx: checkpoints, resuming and pooled metrics."""

from pathlib import Path

import numpy as np
from flwr.app import MetricRecord

from common.config import NUM_CLASSES, TRAIN_SITES, Config
from common.io import load_json, save_json, save_torch
from models.efficientnet import save_model
from models.train import learning_rate
from monitoring.metrics import grading_metrics


class CheckpointMixin:
    """Add to a Flower strategy to save every round and keep the best global model."""

    def setup(self, name: str, folder: Path, config: Config, finished_rounds: int) -> None:
        self.name, self.folder, self.settings = name, folder, config
        self.finished_rounds = finished_rounds
        self.history = load_json(folder / "history.json", [])[:finished_rounds]
        self.state = None

    def configure_train(self, server_round, arrays, config, grid):
        overall = server_round + self.finished_rounds
        config["lr"] = float(learning_rate(self.settings, overall, self.settings.rounds))
        config["seed"] = self.settings.seed + 1000 * overall
        return super().configure_train(server_round, arrays, config, grid)

    def _complete(self, replies, step: str) -> list:
        """Every site must answer, otherwise the average would silently leave one out."""
        replies = list(replies)
        errors = [str(m.error.reason) for m in replies if m.has_error()]
        if errors or len(replies) != len(TRAIN_SITES):
            raise RuntimeError(
                f"{self.name}: {step} got {len(replies) - len(errors)} of {len(TRAIN_SITES)} "
                f"site replies. {' | '.join(errors)}"
            )
        return replies

    def aggregate_train(self, server_round, replies):
        replies = self._complete(replies, "training")
        self.train_metrics = {}
        for message in replies:
            metrics = dict(message.content["metrics"])
            self.train_metrics[TRAIN_SITES[int(metrics["site"])]] = metrics
        arrays, metrics = super().aggregate_train(server_round, replies)
        self.state = arrays.to_torch_state_dict()
        return arrays, metrics

    def aggregate_evaluate(self, server_round, replies):
        replies = self._complete(replies, "evaluation")
        total, sites = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64), {}
        for message in replies:
            metrics = message.content["metrics"]
            site = TRAIN_SITES[int(metrics["site"])]
            matrix = np.array(metrics["confusion"], dtype=np.int64).reshape(total.shape)
            total += matrix
            trained = self.train_metrics[site]
            sites[site] = {
                "qwk": grading_metrics(matrix)["qwk"],
                "accuracy": grading_metrics(matrix)["accuracy"],
                "train_loss": trained["loss"],
                "drift_from_global": trained["drift"],
            }
        overall = server_round + self.finished_rounds
        pooled = grading_metrics(total)
        self.history.append({"round": overall, **pooled, "sites": sites})
        if pooled["qwk"] >= max(row["qwk"] for row in self.history):
            save_model(
                self.folder / "best.pt", self.state, self.settings.image_size,
                self.settings.stored_size, name=self.name, round=overall,
            )
        save_json(self.folder / "history.json", self.history)
        save_torch(self.folder / "last.pt", {"state": self.state, "round": overall})
        print(
            f"{self.name} round {overall}/{self.settings.rounds}: "
            f"validation QWK {pooled['qwk']:.3f}, macro-F1 {pooled['macro_f1']:.3f}",
            flush=True,
        )
        return MetricRecord({"qwk": pooled["qwk"], "accuracy": pooled["accuracy"]})
