"""One simulated hospital. It trains on its own images and sends back only model weights."""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from common.config import TRAIN_SITES, Config
from models.efficientnet import build_model, cpu_state
from models.train import confusion_and_loss, train_epochs
from preprocessing.site_data import load_site


def _receive(message: Message):
    model = build_model(pretrained=False)
    model.load_state_dict(message.content["arrays"].to_torch_state_dict())
    return model


def make_client_app(config: Config, weights: list[float]) -> ClientApp:
    app = ClientApp()

    @app.train()
    def train(message: Message, context: Context) -> Message:
        number = int(context.node_config["partition-id"])
        settings = message.content["config"]
        data = load_site(config, TRAIN_SITES[number], "train")
        model = _receive(message)
        before = [p.detach().clone() for p in model.parameters()]
        loss = train_epochs(
            model, [data], config, torch.tensor(weights),
            lr=settings["lr"],
            epochs=config.local_epochs,
            seed=settings["seed"] + number,
            proximal_mu=float(settings.get("proximal-mu", 0.0)),
        )
        squared = sum(
            (after.detach().cpu() - start).pow(2).sum().item()
            for after, start in zip(model.parameters(), before)
        )
        metrics = {
            "num-examples": len(data), "loss": loss, "drift": squared**0.5, "site": number,
        }
        content = RecordDict(
            {"arrays": ArrayRecord(cpu_state(model)), "metrics": MetricRecord(metrics)}
        )
        return Message(content=content, reply_to=message)

    @app.evaluate()
    def evaluate(message: Message, context: Context) -> Message:
        number = int(context.node_config["partition-id"])
        data = load_site(config, TRAIN_SITES[number], "val")
        matrix, loss = confusion_and_loss(_receive(message), data, config)
        metrics = {
            "num-examples": len(data), "loss": loss, "site": number,
            "confusion": matrix.flatten().tolist(),
        }
        return Message(content=RecordDict({"metrics": MetricRecord(metrics)}), reply_to=message)

    return app
