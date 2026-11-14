from collections import deque
from contextlib import nullcontext
import os
import time

import matplotlib
matplotlib.use("Agg")  # set backend before importing pyplot

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm

from utils import s2_to_rgb


class LIANetTrainer:
    """Reconstruction pretraining loop shared by single-region, joint and
    sequential pretraining. Each sample carries its region id, which selects
    the hash table; the decoder is shared by all regions."""

    def __init__(
            self,
            model,
            training_dataset,
            training_dataloader,
            plot_dataset,
            plot_dataloader,
            optimizer,
            tracker,
            lossfunction,
            scheduler,
            rank,
            world_size,
            paths,
            events,
            tb_writer,
            validation_epochs,
            grad_accum_steps: int = 1,
            start_epoch: int = 1):

        self.model = model
        self.training_dataset = training_dataset
        self.training_dataloader = training_dataloader
        self.plot_dataset = plot_dataset
        self.plot_dataloader = plot_dataloader
        self.optimizer = optimizer
        self.tracker = tracker
        self.rank = rank
        self.world_size = world_size
        self.lossfunction = lossfunction
        self.scheduler = scheduler
        self.paths = paths
        self.events = events
        self.tb_writer = tb_writer
        self.validation_epochs = validation_epochs
        self.grad_accum_steps = int(grad_accum_steps)

        self.use_amp = True
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        self.globalstep = 0  # optimizer steps
        self.loss = 0
        self.start_epoch = int(start_epoch)
        self.current_epoch = self.start_epoch - 1
        self._saved_epochs = set()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @property
    def _bare_model(self):
        m = self.model.module if hasattr(self.model, "module") else self.model
        return m._orig_mod if hasattr(m, "_orig_mod") else m

    def _to_device(self, batch):
        r = self.rank
        return {
            "x_s2": batch["x_s2"].to(r, non_blocking=True).float(),
            "y_s2": batch["y_s2"].to(r, non_blocking=True).float(),
            "s2data": batch["s2data"].to(r, non_blocking=True),
            "time_idx": batch["time_idx"].to(r, non_blocking=True),
            "delta_days": batch["delta_days"].to(r, non_blocking=True),
            "doy_sin": batch["doy_sin"].to(r, non_blocking=True),
            "doy_cos": batch["doy_cos"].to(r, non_blocking=True),
            "region_idx": batch["reg_indx"].to(r, non_blocking=True).long(),
            "mosaic_width": batch["mosaic_width"].to(r, non_blocking=True).long(),
        }

    def _forward(self, b):
        time_mode = self._bare_model.time_mode
        if time_mode == "index":
            t = b["time_idx"]
        elif time_mode in ("sinusoidal", "fourier_learned"):
            t = b["delta_days"]
        elif time_mode == "mlp":
            t = torch.stack([b["delta_days"], b["doy_sin"], b["doy_cos"]], dim=1)  # (B, 3)
        else:
            raise ValueError(f"Unknown time_mode {time_mode}")
        return self.model(t, b["x_s2"], b["y_s2"],
                          region_idx=b["region_idx"], mosaic_width=b["mosaic_width"])

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def fit(self):
        self.model.train()
        for epoch in range(self.start_epoch, self.events.nEpochs + 1):
            self.current_epoch = epoch
            if self.rank == 0:
                self.tb_writer.add_scalar("lr/over_epoch", self.optimizer.param_groups[0]["lr"],
                                          global_step=self.current_epoch)
            self._train_one_epoch()
            if self.scheduler is not None:
                self.scheduler.step()

            if self.current_epoch in self.events.special_save_Epochs:
                self._save_checkpoint()
            if self.current_epoch % self.validation_epochs == 0:
                self.model.eval()
                self._validate()
                self._plot()
                self._save_checkpoint("latest_validation_checkpoint")
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.barrier()
                self.model.train()
        if self.rank == 0:
            self.tb_writer.flush()

    def _train_one_epoch(self):
        pbar_train = tqdm(
            total=len(self.training_dataloader),
            desc=f"EPOCH: {self.current_epoch}",
            leave=False,
            disable=(self.rank != 0),
            position=0,
            dynamic_ncols=True,
        )

        runtime_buffer = deque(maxlen=10)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            self.training_dataloader.sampler.set_epoch(self.current_epoch)

        self.optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        for batch_idx, batch in enumerate(self.training_dataloader, start=1):
            t0 = time.time()
            is_step = batch_idx % self.grad_accum_steps == 0
            accumulated_loss += self._train_one_batch(batch, is_step)
            if is_step:
                self.loss = accumulated_loss
                accumulated_loss = 0.0
                if self.rank == 0:
                    runtime_buffer.append(time.time() - t0)
                    if self.globalstep % 10 == 0:
                        self.tb_writer.add_scalar("train/loss", self.loss.item(), self.globalstep)
                    if self.globalstep % 20 == 0 and len(runtime_buffer) == runtime_buffer.maxlen:
                        self.tb_writer.add_scalar("speed/mean_itter_time", np.mean(runtime_buffer),
                                                  global_step=self.globalstep)
                    if self.globalstep % 500 == 0:
                        device = torch.cuda.current_device()
                        self.tb_writer.add_scalar("gpu/allocated", torch.cuda.memory_allocated(device) / 1024**2,
                                                  global_step=self.globalstep)
                        self.tb_writer.add_scalar("gpu/reserved", torch.cuda.memory_reserved(device) / 1024**2,
                                                  global_step=self.globalstep)
            pbar_train.update(1)

        pbar_train.close()

    def _train_one_batch(self, batch, is_step: bool) -> torch.Tensor:
        """Forward/backward one micro-batch; step the optimizer if is_step.
        Returns this micro-batch's contribution to the step loss."""
        b = self._to_device(batch)

        # Skip the DDP gradient all-reduce on accumulation-only micro-batches.
        sync_ctx = nullcontext() if is_step or not hasattr(self.model, "no_sync") else self.model.no_sync()
        with sync_ctx:
            with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=torch.float16):
                recon_prediction = self._forward(b)
                loss = self.lossfunction(recon_prediction, b["s2data"]) / self.grad_accum_steps
            self.scaler.scale(loss).backward()

        if is_step:
            self.scaler.unscale_(self.optimizer)
            clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self.globalstep += 1
        return loss.detach()

    # ------------------------------------------------------------------
    # validation / plotting
    # ------------------------------------------------------------------
    def _validate(self):
        self.tracker.increment()
        current_eval_cycle = self.tracker.n_steps - 1
        with torch.no_grad():
            pbar_val = tqdm(
                total=len(self.plot_dataloader),
                desc="validation",
                leave=False,
                disable=(self.rank != 0),
                dynamic_ncols=True,
                position=1,
            )
            for batch in self.plot_dataloader:
                b = self._to_device(batch)
                recon_prediction = self._forward(b).contiguous()
                self.tracker.update(recon_prediction, b["s2data"].contiguous())
                pbar_val.update(1)
            pbar_val.close()

            results = self.tracker.compute_all()
            if self.rank == 0:
                for key, val in results.items():
                    self.tb_writer.add_scalar(f"val/{key}", val[current_eval_cycle], global_step=self.globalstep)

    def _plot(self):
        if self.rank != 0:
            return
        with torch.no_grad():
            batch = next(iter(self.plot_dataloader))
            b = self._to_device(batch)
            recon_prediction = self._forward(b).detach().float().cpu().numpy()
            date_str = batch["date_str"]
            for ijk in range(min(10, recon_prediction.shape[0])):
                fig, ax = plt.subplots(1, 2, figsize=(15, 10))
                gt_np = b["s2data"][ijk].detach().float().cpu().numpy()
                ax[0].imshow(s2_to_rgb(gt_np))
                ax[0].set_title(f"GT region:{int(b['region_idx'][ijk])} x:{int(b['x_s2'][ijk])} "
                                f"y:{int(b['y_s2'][ijk])} t:{date_str[ijk]}")
                ax[1].imshow(s2_to_rgb(recon_prediction[ijk]))
                ax[1].set_title("predicted")
                for a in ax.flatten():
                    a.axis("off")
                plt.tight_layout()
                self.tb_writer.add_figure(f"example_output_{ijk}", fig, global_step=self.globalstep)
                plt.close(fig)

    # ------------------------------------------------------------------
    # checkpoints
    # ------------------------------------------------------------------
    def _save_checkpoint(self, name_overwrite=None):
        if self.rank != 0:
            return
        if name_overwrite is None:
            outputloc = os.path.join(self.paths.checkpoint_dir,
                                     f"checkpoint_Epoch{self.current_epoch}_Iteration{self.globalstep}.pt")
            self._saved_epochs.add(self.current_epoch)
        else:
            outputloc = os.path.join(self.paths.checkpoint_dir, f"{name_overwrite}.pt")
        state = {
            'epoch': self.current_epoch,
            'global_step': self.globalstep,
            'model_state_dict': self._bare_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler is not None else None,
            'scaler_state_dict': self.scaler.state_dict(),
            'loss': float(self.loss),
        }
        # Write to a temporary file and rename: a job killed mid-save (e.g. by
        # a SLURM time limit) never leaves a truncated checkpoint behind.
        tmp = outputloc + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, outputloc)

    def restore(self, checkpoint):
        """Restore optimizer/scheduler/AMP state to continue an interrupted run."""
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler is not None:
            if checkpoint.get("scheduler_state_dict") is not None:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            else:  # checkpoints written before scheduler state was saved
                for _ in range(int(checkpoint["epoch"])):
                    self.scheduler.step()
        if checkpoint.get("scaler_state_dict") is not None:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        self.globalstep = int(checkpoint["global_step"])
        self.start_epoch = int(checkpoint["epoch"]) + 1
        self.current_epoch = int(checkpoint["epoch"])
        self._saved_epochs.add(self.current_epoch)

    def finalize(self):
        # Always keep the final weights, under the epoch they belong to.
        if self.current_epoch not in self._saved_epochs:
            self._save_checkpoint()
        if self.current_epoch % self.validation_epochs != 0:
            self._save_checkpoint("latest_validation_checkpoint")
        if self.rank == 0:
            self.tb_writer.close()
            with open(os.path.join(self.paths.savepath, "TRAINING_COMPLETE"), "w") as f:
                f.write(f"epoch {self.current_epoch}\nglobal_step {self.globalstep}\n")
