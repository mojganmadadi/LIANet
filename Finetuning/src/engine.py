"""Model construction, forward pass, loss and evaluation shared by
finetune.py and evaluate.py."""
import os

import torch
from torchmetrics import MetricCollection
from torchmetrics.classification import (MulticlassAccuracy, MulticlassF1Score,
                                         MulticlassJaccardIndex, MulticlassPrecision,
                                         MulticlassRecall)
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError
from tqdm import tqdm

from models.baselines import MicroUNet, UNet
from models.downstream import DownstreamModel

MODELS = ("lianet", "unet", "micro_unet")


def pretrained_name(pretrained_dir: str) -> str:
    """Experiment name of a pretraining run directory (<experiment>/<timestamp|latest>)."""
    return os.path.basename(os.path.dirname(os.path.realpath(pretrained_dir.rstrip("/"))))


def build_model(model_name: str, task, pretrained_dir=None):
    if model_name == "lianet":
        if not pretrained_dir:
            raise ValueError("model=lianet requires pretrained=<pretraining run directory>")
        return DownstreamModel(
            pretrained_dir=pretrained_dir,
            adaption_strategy=task.lianet_head,
            num_classes=task.num_classes,
        )
    if model_name == "unet":
        return UNet(n_channels=12, n_classes=task.num_classes, backbone_size="small", bilinear=True,
                    activation=task.activation, upsample_4x=task.upsample_4x)
    if model_name == "micro_unet":
        return MicroUNet(n_channels=12, num_classes=task.num_classes, bilinear=True,
                         activation=task.activation, upsample_4x=task.upsample_4x)
    raise ValueError(f"model must be one of {MODELS}, got {model_name}")


def check_regions(model, regions):
    """LIANet can only predict for regions it was pretrained on."""
    if isinstance(model, DownstreamModel):
        missing = [r for r in regions if r not in model.region_ids]
        if missing:
            raise ValueError(f"Regions {missing} are not part of the pretrained model "
                             f"(it represents {sorted(model.region_ids)}).")


def forward(model, batch, device):
    """Returns (prediction, label) for a batch."""
    label = batch["label"].to(device)
    if isinstance(model, DownstreamModel):
        ids = [model.region_ids[r] for r in batch["region"]]
        region_idx = ids[0] if len(set(ids)) == 1 else torch.tensor(ids, device=device)
        _, out = model(batch["delta_days"].to(device), batch["x_s2"].to(device),
                       batch["y_s2"].to(device), region_idx)
    else:
        out = model(batch["s2data"].to(device))
    return out, label


def build_loss(task):
    if task.loss == "cross_entropy":
        ignore = task.ignore_index if task.ignore_index is not None else -100
        ce = torch.nn.CrossEntropyLoss(ignore_index=ignore)
        return lambda out, label: ce(out.float(), label.long())
    if task.loss == "huber":
        huber = torch.nn.HuberLoss(delta=0.1)
        return lambda out, label: huber(out[:, 0].float(), label.float())
    raise ValueError(f"Unknown loss {task.loss}")


def build_metrics(task, device):
    if task.task_type == "regression":
        metrics = {"mae": MeanAbsoluteError(), "mse": MeanSquaredError()}
    else:
        kw = dict(num_classes=task.num_classes, ignore_index=task.ignore_index)
        metrics = {
            "jaccard_macro": MulticlassJaccardIndex(average="macro", **kw),
            "precision_macro": MulticlassPrecision(average="macro", **kw),
            "f1_macro": MulticlassF1Score(average="macro", **kw),
            "recall_macro": MulticlassRecall(average="macro", **kw),
            "accuracy_macro": MulticlassAccuracy(average="macro", **kw),
            "accuracy_micro": MulticlassAccuracy(average="micro", **kw),
        }
    return MetricCollection(metrics).to(device)


@torch.no_grad()
def evaluate(model, loader, task, device, desc="eval"):
    """Metrics accumulated over the whole loader (macro averages over classes)."""
    model.eval()
    metrics = build_metrics(task, device)
    for batch in tqdm(loader, desc=desc, leave=False):
        out, label = forward(model, batch, device)
        if task.task_type == "regression":
            metrics.update(out[:, 0].float(), label.float())
        else:
            metrics.update(out.float(), label)
    return {k: float(v) for k, v in metrics.compute().items()}


def save_checkpoint(model, path, extra=None):
    """LIANet: only the trained head (the frozen part comes from the pretrained
    run); baselines: all weights."""
    if isinstance(model, DownstreamModel):
        state, partial = model.trainable_state_dict(), True
    else:
        state, partial = model.state_dict(), False
    tmp = path + ".tmp"
    torch.save({"model_state_dict": state, "trainable_only": partial, **(extra or {})}, tmp)
    os.replace(tmp, path)


def load_checkpoint(model, path):
    ckpt = torch.load(path, map_location="cpu")
    sd = ckpt["model_state_dict"]
    if ckpt.get("trainable_only"):
        missing, unexpected = model.load_state_dict(sd, strict=False)
        missing = [k for k in missing if k.startswith("new_head.")]
        if missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch: missing {missing}, unexpected {unexpected}")
    else:
        model.load_state_dict(sd, strict=True)
    return ckpt
