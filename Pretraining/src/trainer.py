"""Distributed setup for LIANet pretraining (single-region, joint, sequential)."""
# torch must be imported before numpy (MKL / libgomp threading-layer conflict).
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

import json
import os
import platform
import random
import socket
import subprocess
from datetime import datetime
from types import SimpleNamespace

import hydra
import numpy as np
from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from torchinfo import summary
from torchmetrics import MetricCollection, MetricTracker


# ---------------------------------------------------------------------------
# Process setup
# ---------------------------------------------------------------------------

def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ddp_setup(rank: int, world_size: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    init_process_group(backend="nccl", rank=rank, world_size=world_size)


def set_seed(seed, deterministic, benchmark):
    assert isinstance(seed, int), "Seed must be an integer"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = benchmark


def _git_commit() -> str:
    try:
        src = os.path.dirname(os.path.abspath(__file__))
        out = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", src, "status", "--porcelain"],
                               capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return "unknown"
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def _create_run_dirs(config: DictConfig, world_size: int, accum_steps: int):
    """Create <outputpath>/<experimentname>/<timestamp>/ and the `latest` link."""
    date_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    experiment_dir = os.path.join(config.outputpath, config.experimentname)
    savepath = os.path.join(experiment_dir, date_time)
    checkpoint_dir = os.path.join(savepath, "model_checkpoints")
    log_dir = os.path.join(savepath, "logs")
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # Resolved config: fine-tuning re-creates the model from this file.
    with open(os.path.join(savepath, "used_parameters.json"), "w") as f:
        json.dump(OmegaConf.to_container(config, resolve=True), f, indent=2)

    with open(os.path.join(savepath, "run_info.json"), "w") as f:
        json.dump({
            "git_commit": _git_commit(),
            "hostname": platform.node(),
            "world_size": world_size,
            "per_gpu_batch_size": int(config.dataloader_train.batch_size),
            "grad_accum_steps": accum_steps,
            "global_batch_size": int(config.global_batch_size),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        }, f, indent=2)

    latest = os.path.join(experiment_dir, "latest")
    tmp = latest + f".tmp{os.getpid()}"
    os.symlink(date_time, tmp)
    os.replace(tmp, latest)  # atomic update of the `latest` link

    return date_time, savepath, checkpoint_dir, log_dir


def _gradient_accumulation_steps(config: DictConfig, world_size: int) -> int:
    per_step = int(config.dataloader_train.batch_size) * world_size
    if config.global_batch_size % per_step != 0:
        raise ValueError(
            f"global_batch_size={config.global_batch_size} is not divisible by "
            f"batch_size x n_gpus = {config.dataloader_train.batch_size} x {world_size}. "
            "Adjust dataloader_train.batch_size.")
    accum = config.global_batch_size // per_step
    batches_per_rank = config.dataset_train.iterations_per_epoch // per_step
    if batches_per_rank % accum != 0:
        raise ValueError("iterations_per_epoch must give a whole number of optimizer steps per epoch.")
    return accum


def _validate_config(config: DictConfig):
    region_ids = sorted(int(k) for k in config.region_list.keys())
    if region_ids != list(range(len(region_ids))):
        raise ValueError(f"region_list ids must be 0..N-1, got {region_ids}")
    if len(region_ids) != config.model.num_regions:
        raise ValueError(
            f"model.num_regions={config.model.num_regions} but region_list has "
            f"{len(region_ids)} regions.")
    if config.train_region_ids and not config.resume_checkpoint:
        raise ValueError("train_region_ids requires resume_checkpoint "
                         "(leave it empty for a fresh pretraining run).")
    if config.resume_checkpoint and not config.train_region_ids:
        raise ValueError("resume_checkpoint requires train_region_ids: the ids of the new regions.")
    if config.resume_checkpoint and config.optimizer.get("weight_decay", 0) != 0:
        raise ValueError("Sequential pretraining requires optimizer.weight_decay=0, "
                         "otherwise the frozen hash tables would decay.")


# ---------------------------------------------------------------------------
# Sequential pretraining helpers
# ---------------------------------------------------------------------------

def _get_checkpoint_state_dict(checkpoint):
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    normalized = {}
    for key, value in state_dict.items():
        for prefix in ("module.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        normalized[key] = value
    return normalized


def _load_sequential_checkpoint(model: nn.Module, checkpoint_path: str, train_region_ids):
    """Load a pretrained model into a model with more regions.

    Existing hash tables are copied to rows 0..K-1; rows in train_region_ids
    keep their fresh initialisation. Returns a copy of the loaded tables so the
    frozen rows can be verified after training.
    """
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"resume_checkpoint not found: {checkpoint_path}")

    if checkpoint_path.endswith(".safetensors"):  # released model
        from safetensors.torch import load_file
        checkpoint = load_file(checkpoint_path)
    else:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = _get_checkpoint_state_dict(checkpoint)
    old_tables = state_dict.pop("encoder.tables", None)
    if old_tables is None:
        raise KeyError("Checkpoint does not contain encoder.tables.")

    new_tables = model.encoder.tables.detach().cpu()
    if old_tables.ndim != 3 or new_tables.ndim != 3:
        raise ValueError("Hash tables must have shape [regions, table_size, features].")
    if old_tables.shape[1:] != new_tables.shape[1:]:
        raise ValueError(
            f"Hash-table dimensions differ: checkpoint {tuple(old_tables.shape)} "
            f"vs model {tuple(new_tables.shape)}.")
    if old_tables.shape[0] > new_tables.shape[0]:
        raise ValueError("The expanded model cannot have fewer region rows than the checkpoint.")
    expected_new = list(range(old_tables.shape[0], new_tables.shape[0]))
    if sorted(train_region_ids) != expected_new:
        raise ValueError(
            f"Checkpoint has {old_tables.shape[0]} regions and the model "
            f"{new_tables.shape[0]}; train_region_ids must be {expected_new}, "
            f"got {list(train_region_ids)}.")

    new_tables[:old_tables.shape[0]].copy_(old_tables)
    state_dict["encoder.tables"] = new_tables
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch. Missing: {missing}; unexpected: {unexpected}")
    return old_tables


def _configure_sequential_training(model: nn.Module, train_region_ids):
    """Freeze everything except the hash-table rows of the new regions."""
    for parameter in model.parameters():
        parameter.requires_grad = False

    model.encoder.tables.requires_grad = True
    train_rows = torch.zeros(
        model.encoder.tables.shape[0],
        device=model.encoder.tables.device,
        dtype=model.encoder.tables.dtype,
    )
    train_rows[list(train_region_ids)] = 1
    model.encoder.tables.register_hook(
        lambda gradient: gradient * train_rows[:, None, None]
    )


def _verify_frozen_tables(model: nn.Module, old_tables: torch.Tensor):
    m = model.module if hasattr(model, "module") else model
    m = m._orig_mod if hasattr(m, "_orig_mod") else m
    current = m.encoder.tables.detach()[:old_tables.shape[0]].cpu()
    if not torch.equal(current, old_tables):
        max_diff = (current - old_tables).abs().max().item()
        raise RuntimeError(f"Frozen hash tables changed during sequential pretraining (max diff {max_diff}).")
    print(f"Verified: the {old_tables.shape[0]} pre-existing hash table(s) are unchanged.")


# ---------------------------------------------------------------------------
# Continuing interrupted runs (e.g. after a SLURM time limit)
# ---------------------------------------------------------------------------

# Keys that may differ between the original run and its continuation.
_CONTINUE_IGNORED_KEYS = ("continue_run", "stop_after_epoch", "gpus",
                          "dataloader_train.num_workers", "dataloader_plot.num_workers",
                          "paths.", "outputpath", "dataset_train.topdir_dataset",
                          "dataset_plot.topdir_dataset", "resume_checkpoint")


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and k != "region_list":
            out.update(_flatten(v, key + "."))
        else:
            out[key] = json.dumps(v, sort_keys=True)
    return out


def _resolve_continue_run(config: DictConfig):
    """Return the run directory to continue, or None for a fresh run.

    continue_run=auto continues <outputpath>/<experimentname>/latest if it has a
    checkpoint and has not finished; an explicit path continues that run.
    Returns "DONE" if the run to continue has already finished.
    """
    cont = config.get("continue_run")
    if not cont:
        return None
    if cont == "auto":
        run_dir = os.path.join(config.outputpath, config.experimentname, "latest")
        if not os.path.isfile(os.path.join(run_dir, "model_checkpoints", "latest_validation_checkpoint.pt")):
            print(f"continue_run=auto: no previous run in {run_dir}, starting a fresh run.")
            return None
    else:
        run_dir = cont
        if not os.path.isfile(os.path.join(run_dir, "model_checkpoints", "latest_validation_checkpoint.pt")):
            raise FileNotFoundError(f"continue_run: no checkpoint found in {run_dir}/model_checkpoints")
    run_dir = os.path.realpath(run_dir)
    if os.path.isfile(os.path.join(run_dir, "TRAINING_COMPLETE")):
        print(f"Run {run_dir} has already finished; nothing to do.")
        return "DONE"

    with open(os.path.join(run_dir, "used_parameters.json")) as f:
        previous = _flatten(json.load(f))
    current = _flatten(OmegaConf.to_container(config, resolve=True))
    differing = sorted(
        k for k in set(previous) | set(current)
        if previous.get(k) != current.get(k)
        and not any(k == i or k.startswith(i) for i in _CONTINUE_IGNORED_KEYS)
    )
    if differing:
        details = "\n".join(f"  {k}: run={previous.get(k)} now={current.get(k)}" for k in differing)
        raise ValueError(f"Cannot continue {run_dir}: the configuration differs:\n{details}")
    return run_dir


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def setup_and_start_training(rank: int, world_size: int, port: int, config: DictConfig,
                             continue_dir=None):
    ddp_setup(rank, world_size, port=port)

    # Seed inside each process: mp.spawn starts fresh interpreters, so seeding
    # the parent alone has no effect. DDP broadcasts rank 0's initial weights.
    set_seed(int(config.seed) + rank, config.deterministic, config.benchmark)

    accum_steps = _gradient_accumulation_steps(config, world_size)

    if rank == 0 and continue_dir is None:
        obj_list = list(_create_run_dirs(config, world_size, accum_steps))
    elif rank == 0:
        obj_list = [os.path.basename(continue_dir), continue_dir,
                    os.path.join(continue_dir, "model_checkpoints"), os.path.join(continue_dir, "logs")]
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        with open(os.path.join(continue_dir, f"run_info_continued_{stamp}.json"), "w") as f:
            json.dump({"git_commit": _git_commit(), "hostname": platform.node(),
                       "world_size": world_size, "grad_accum_steps": accum_steps,
                       "gpu": torch.cuda.get_device_name(0)}, f, indent=2)
    else:
        obj_list = [None, None, None, None]
    dist.broadcast_object_list(obj_list, src=0)
    date_time, savepath, checkpoint_dir, log_dir = obj_list

    paths = SimpleNamespace(savepath=savepath, checkpoint_dir=checkpoint_dir, log_dir=log_dir)
    n_epochs_to_run = int(config.nEpochs)
    if config.stop_after_epoch is not None:
        n_epochs_to_run = min(n_epochs_to_run, int(config.stop_after_epoch))
    events = SimpleNamespace(
        nEpochs=n_epochs_to_run,
        special_save_Epochs=list(config.special_save_Epochs),
    )

    tb_writer = SummaryWriter(log_dir=log_dir) if rank == 0 else None
    if rank == 0:
        print(f"Run directory: {savepath}")
        print(f"{world_size} GPU(s) x batch {config.dataloader_train.batch_size} x "
              f"{accum_steps} accumulation step(s) = global batch {config.global_batch_size}")
        tb_writer.add_text("Parameters", OmegaConf.to_yaml(config, resolve=True))

    # ---- data ----
    training_dataset = hydra.utils.instantiate(config.dataset_train)
    train_sampler = DistributedSampler(training_dataset, num_replicas=world_size,
                                       rank=rank, shuffle=True, seed=int(config.seed))
    training_dataloader = hydra.utils.instantiate(
        config.dataloader_train,
        dataset=training_dataset,
        sampler=train_sampler,
        shuffle=False,
        pin_memory=True,
        persistent_workers=True,
    )

    plot_dataset = hydra.utils.instantiate(config.dataset_plot)
    plot_dataloader = hydra.utils.instantiate(
        config.dataloader_plot,
        dataset=plot_dataset,
        shuffle=False,
        pin_memory=True,
        persistent_workers=True,
    )

    lossfunction = hydra.utils.instantiate(config.lossfunction).cuda(rank)

    # ---- model ----
    model = hydra.utils.instantiate(config.model).cuda(rank)
    old_tables = None
    if config.resume_checkpoint:
        if rank == 0:
            print(f"Sequential pretraining: loading {config.resume_checkpoint}, "
                  f"training region(s) {list(config.train_region_ids)} only.")
        old_tables = _load_sequential_checkpoint(model, config.resume_checkpoint,
                                                 list(config.train_region_ids))
        _configure_sequential_training(model, list(config.train_region_ids))
    continue_ckpt = None
    if continue_dir is not None:
        continue_ckpt = torch.load(
            os.path.join(continue_dir, "model_checkpoints", "latest_validation_checkpoint.pt"),
            map_location="cpu")
        model.load_state_dict(continue_ckpt["model_state_dict"], strict=True)
        if rank == 0:
            print(f"Continuing {continue_dir} from epoch {continue_ckpt['epoch']} "
                  f"(step {continue_ckpt['global_step']}).")
    model = torch.compile(model)
    model = DDP(
        model,
        device_ids=[rank],
        output_device=rank,
        find_unused_parameters=False,
        gradient_as_bucket_view=False,
        broadcast_buffers=False)

    if rank == 0:
        summary(model)

    optimizer = hydra.utils.instantiate(
        config.optimizer,
        params=[p for p in model.parameters() if p.requires_grad],
    )
    scheduler = hydra.utils.instantiate(config.scheduler, optimizer=optimizer)

    list_of_metrics, metric_maximize_list = hydra.utils.instantiate(config.validation_metrics)
    metric_coll = MetricCollection(list_of_metrics).cuda(rank)
    tracker = MetricTracker(metric_coll, maximize=metric_maximize_list)

    trainer = hydra.utils.instantiate(
        config.trainroutine,
        model=model,
        training_dataset=training_dataset,
        training_dataloader=training_dataloader,
        plot_dataset=plot_dataset,
        plot_dataloader=plot_dataloader,
        optimizer=optimizer,
        tracker=tracker,
        lossfunction=lossfunction,
        scheduler=scheduler,
        rank=rank,
        world_size=world_size,
        paths=paths,
        events=events,
        tb_writer=tb_writer,
        validation_epochs=config.validation_epochs,
        grad_accum_steps=accum_steps,
    )

    if continue_ckpt is not None:
        trainer.restore(continue_ckpt)
        del continue_ckpt
        # New random stream for the remaining epochs (the data loader workers
        # draw their seeds when training starts), instead of replaying epoch 1.
        set_seed(int(config.seed) + rank + 1000 * trainer.start_epoch,
                 config.deterministic, config.benchmark)

    trainer.fit()
    trainer.finalize()

    if old_tables is not None and rank == 0:
        _verify_frozen_tables(model, old_tables)

    destroy_process_group()


def runDistributed(config: DictConfig):
    if config.resume_checkpoint and config.dataset_train.sampling_region_ids is None:
        # By default, sequential pretraining samples only the new region(s).
        config.dataset_train.sampling_region_ids = list(config.train_region_ids)
    _validate_config(config)
    continue_dir = _resolve_continue_run(config)
    if continue_dir == "DONE":
        return
    if config.resume_checkpoint:
        if continue_dir is not None:
            # Keep the stage-1 checkpoint the run actually started from.
            with open(os.path.join(continue_dir, "used_parameters.json")) as f:
                config.resume_checkpoint = json.load(f)["resume_checkpoint"]
        else:
            # Record the real file, not a `latest` link that may move later.
            config.resume_checkpoint = os.path.realpath(config.resume_checkpoint)

    world_size = torch.cuda.device_count()
    if world_size == 0:
        raise RuntimeError("LIANet pretraining requires at least one CUDA GPU.")

    port = int(os.environ.get("MASTER_PORT", 0)) or _find_free_port()
    mp.spawn(setup_and_start_training,
             args=(world_size, port, config, continue_dir),
             nprocs=world_size)
