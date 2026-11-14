"""Cross-region fine-tuning: train on labelled source region(s), evaluate on
target region(s) that were never seen with labels.

    python finetune.py task=burnscars pretrained=$LIANET_RESULTS/pretraining/burnscars_joint_2regions/latest \
        'source_regions=[T11SMT]' 'target_regions=[T16REV]' seed=42

Protocol (identical for every task, model and number of source regions):
  * train on the source regions' training split for a fixed number of epochs;
  * the final model is evaluated (no checkpoint selection on any target data);
  * targets are evaluated on their held-out split: the validation dates
    (BurnScars), the held-out locations (buildings) or fold `val_fold` (PASTIS);
  * the source validation split is only monitored (TensorBoard).

Writes <output_dir>/{config.yaml, last.pt, results.json}. A run whose
results.json exists is skipped unless overwrite=true.
"""
import json
import os
import random

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from data import RegionBatchSampler, build_dataset
from engine import (build_loss, build_model, check_regions, evaluate, forward,
                    pretrained_name, save_checkpoint)
from lr_scheduler import CosineAnnealingWarmupLR


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_hparams(cfg):
    defaults = cfg.task.hparams[cfg.model]
    return {k: (cfg[k] if cfg.get(k) is not None else defaults[k])
            for k in ("batch_size", "learning_rate", "epochs", "warmup_epochs")}


def default_output_dir(cfg):
    model_tag = cfg.model if cfg.model != "lianet" else f"lianet__{pretrained_name(cfg.pretrained)}"
    pair = f"{'+'.join(cfg.source_regions)}_to_{'+'.join(cfg.target_regions)}"
    parts = [cfg.paths.results_root, "finetuning", cfg.task.name, model_tag, pair]
    if cfg.val_fold is not None:
        parts.append(f"fold{cfg.val_fold}")
    parts.append(f"seed{cfg.seed}")
    return os.path.join(*parts)


def make_loader(dataset, batch_size, num_workers, shuffle, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(dataset,
                      batch_sampler=RegionBatchSampler(dataset, batch_size, shuffle=shuffle, generator=g),
                      num_workers=num_workers, pin_memory=True)


@hydra.main(version_base=None, config_path="configs", config_name="finetune")
def main(cfg: DictConfig):
    overlap = set(cfg.source_regions) & set(cfg.target_regions)
    if overlap and not cfg.allow_source_target_overlap:
        raise ValueError(f"Regions {sorted(overlap)} are both source and target.")
    if cfg.task.dataset == "pastis" and cfg.val_fold is None:
        raise ValueError("PASTIS requires val_fold (1-5): fold k is held out in every region.")

    out_dir = cfg.output_dir or default_output_dir(cfg)
    if os.path.isfile(os.path.join(out_dir, "results.json")) and not cfg.overwrite:
        print(f"{out_dir} already has results.json; skipping (overwrite=true to rerun).")
        return
    os.makedirs(out_dir, exist_ok=True)
    hp = resolve_hparams(cfg)
    OmegaConf.save(cfg, os.path.join(out_dir, "config.yaml"), resolve=True)
    print(f"Output: {out_dir}\nHyperparameters: {hp}")

    set_seed(cfg.seed)
    device = torch.device("cuda")
    task = cfg.task

    # ---- data ----
    train_ds = build_dataset(task, cfg.paths.data_root, list(cfg.source_regions), "train", cfg.val_fold)
    source_val_ds = build_dataset(task, cfg.paths.data_root, list(cfg.source_regions), "val", cfg.val_fold)
    train_loader = make_loader(train_ds, hp["batch_size"], cfg.num_workers, True, cfg.seed)
    source_val_loader = make_loader(source_val_ds, cfg.eval_batch_size, cfg.num_workers, False, cfg.seed)
    print(f"{len(train_ds)} training / {len(source_val_ds)} source validation samples")

    # ---- model ----
    model = build_model(cfg.model, task, cfg.pretrained).to(device)
    check_regions(model, list(cfg.source_regions) + list(cfg.target_regions))
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    print(f"Trainable parameters: {n_trainable / 1e6:.2f} M")

    criterion = build_loss(task)
    optimizer = torch.optim.AdamW(trainable, lr=hp["learning_rate"])
    scheduler = CosineAnnealingWarmupLR(optimizer, warmup_epochs=hp["warmup_epochs"],
                                        max_epochs=hp["epochs"],
                                        min_lr=cfg.min_lr_ratio * hp["learning_rate"])
    writer = SummaryWriter(log_dir=os.path.join(out_dir, "logs"))

    # ---- training ----
    step = 0
    for epoch in range(hp["epochs"]):
        model.train()
        for batch in tqdm(train_loader, desc=f"epoch {epoch + 1}/{hp['epochs']}", leave=False):
            optimizer.zero_grad(set_to_none=True)
            out, label = forward(model, batch, device)
            loss = criterion(out, label)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}, step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            if step % 10 == 0:
                writer.add_scalar("train/loss", loss.item(), step)
            step += 1
        writer.add_scalar("train/learning_rate", scheduler.get_last_lr()[0], epoch)
        scheduler.step()

        if (epoch + 1) % cfg.validate_every_n_epochs == 0 or epoch + 1 == hp["epochs"]:
            for k, v in evaluate(model, source_val_loader, task, device, "source val").items():
                writer.add_scalar(f"source_val/{k}", v, epoch + 1)

    save_checkpoint(model, os.path.join(out_dir, "last.pt"),
                    extra={"epoch": hp["epochs"], "config": OmegaConf.to_container(cfg, resolve=True)})

    # ---- cross-region evaluation of the final model ----
    results = {"hyperparameters": hp, "trainable_parameters": n_trainable, "targets": {}}
    results["source_val"] = evaluate(model, source_val_loader, task, device, "source val")
    for target in cfg.target_regions:
        target_ds = build_dataset(task, cfg.paths.data_root, [target], "val", cfg.val_fold)
        loader = make_loader(target_ds, cfg.eval_batch_size, cfg.num_workers, False, cfg.seed)
        results["targets"][target] = evaluate(model, loader, task, device, f"target {target}")
        for k, v in results["targets"][target].items():
            writer.add_scalar(f"target_{target}/{k}", v, hp["epochs"])
    writer.close()

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["targets"], indent=2))


if __name__ == "__main__":
    main()
