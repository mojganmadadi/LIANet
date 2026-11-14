"""LIANet fine-tuning model: frozen pretrained LIANet + trainable task head.

The pretrained hash tables, time encoder and decoder trunk are frozen; the
decoder's final reconstruction layer is replaced by a new convolutional head
(~0.89M parameters). `replace_final_block_4x` upsamples by 4 for labels at
2.5 m (building footprints).
"""
import json
import os
from typing import Literal

import hydra
import omegaconf
import torch
import torch.nn as nn

from models.LIANet import LIANetLight  # noqa: F401  (also puts the repo root on sys.path)
from lianet.model_utils import group_norm


def load_pretrained_lianet(pretrained_dir: str,
                           checkpoint: str = "model_checkpoints/latest_validation_checkpoint.pt"):
    """Rebuild a pretrained LIANet from its run directory and load its weights (strict).

    Works with pretraining run directories (model_checkpoints/*.pt) and with
    released models (model.safetensors next to used_parameters.json).
    """
    with open(os.path.join(pretrained_dir, "used_parameters.json")) as f:
        config = omegaconf.OmegaConf.create(json.load(f))
    config = omegaconf.OmegaConf.create(omegaconf.OmegaConf.to_container(config, resolve=True))
    model = hydra.utils.instantiate(config.model)
    released = os.path.join(pretrained_dir, "model.safetensors")
    if os.path.isfile(released):
        from safetensors.torch import load_file
        sd = load_file(released)
    else:
        state = torch.load(os.path.join(pretrained_dir, checkpoint), map_location="cpu")
        sd = state.get("model_state_dict", state)
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model, config


def region_ids_of(pretrained_config) -> dict:
    """{tile: region_id} from the pretraining region_list."""
    ids = {}
    for region_id, tiles in pretrained_config.region_list.items():
        for tile in tiles:
            ids[str(tile)] = int(region_id)
    return ids


class DownstreamModel(nn.Module):
    def __init__(
        self,
        pretrained_dir: str,
        adaption_strategy: Literal["replace_final_block", "replace_final_block_4x"],
        num_classes: int,
        activation: Literal["none", "relu", "leakyrelu", "sigmoid"] = "none",
        checkpoint: str = "model_checkpoints/latest_validation_checkpoint.pt",
    ):
        super().__init__()
        self.generator, self.pretrained_config = load_pretrained_lianet(pretrained_dir, checkpoint)
        self.region_ids = region_ids_of(self.pretrained_config)
        trunk_out_ch = 128

        if activation == "none":
            self.final_activation = nn.Identity()
        elif activation == "relu":
            self.final_activation = nn.ReLU()
        elif activation == "leakyrelu":
            self.final_activation = nn.LeakyReLU()
        elif activation == "sigmoid":
            self.final_activation = nn.Sigmoid()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        if adaption_strategy == "replace_final_block":
            self.new_head = nn.Sequential(
                # ---- extra capacity at full width ----
                nn.Conv2d(trunk_out_ch, trunk_out_ch, kernel_size=3, padding=1),
                group_norm(trunk_out_ch),
                nn.ReLU(inplace=True),

                nn.Conv2d(trunk_out_ch, trunk_out_ch, kernel_size=3, padding=1),
                group_norm(trunk_out_ch),
                nn.ReLU(inplace=True),

                nn.Conv2d(trunk_out_ch, trunk_out_ch, kernel_size=3, padding=1),
                group_norm(trunk_out_ch),
                nn.ReLU(inplace=True),

                nn.Conv2d(trunk_out_ch, trunk_out_ch, kernel_size=3, padding=1),
                group_norm(trunk_out_ch),
                nn.ReLU(inplace=True),

                # ---- down to half width (deeper than before) ----
                nn.Conv2d(trunk_out_ch, trunk_out_ch // 2, kernel_size=3, padding=1),
                group_norm(trunk_out_ch // 2),
                nn.ReLU(inplace=True),

                nn.Conv2d(trunk_out_ch // 2, trunk_out_ch // 2, kernel_size=3, padding=1),
                group_norm(trunk_out_ch // 2),
                nn.ReLU(inplace=True),

                nn.Conv2d(trunk_out_ch // 2, trunk_out_ch // 2, kernel_size=3, padding=1),
                group_norm(trunk_out_ch // 2),
                nn.ReLU(inplace=True),

                nn.Conv2d(trunk_out_ch // 2, trunk_out_ch // 2, kernel_size=3, padding=1),
                group_norm(trunk_out_ch // 2),
                nn.ReLU(inplace=True),

                # ---- down to quarter width (extra depth) ----
                nn.Conv2d(trunk_out_ch // 2, trunk_out_ch // 4, kernel_size=3, padding=1),
                group_norm(trunk_out_ch // 4),
                nn.ReLU(inplace=True),

                nn.Conv2d(trunk_out_ch // 4, trunk_out_ch // 4, kernel_size=3, padding=1),
                group_norm(trunk_out_ch // 4),
                nn.ReLU(inplace=True),

                # ---- classifier ----
                nn.Conv2d(trunk_out_ch // 4, num_classes, kernel_size=3, padding=1),
            )

        elif adaption_strategy == "replace_final_block_4x":
            self.new_head = nn.Sequential(
                # ---- extra capacity at full width ----
                nn.Conv2d(trunk_out_ch, trunk_out_ch, kernel_size=3, padding=1),
                group_norm(trunk_out_ch),
                nn.ReLU(inplace=True),

                nn.Conv2d(trunk_out_ch, trunk_out_ch, kernel_size=3, padding=1),
                group_norm(trunk_out_ch),
                nn.ReLU(inplace=True),

                nn.Conv2d(trunk_out_ch, trunk_out_ch, kernel_size=3, padding=1),
                group_norm(trunk_out_ch),
                nn.ReLU(inplace=True),

                nn.Conv2d(trunk_out_ch, trunk_out_ch, kernel_size=3, padding=1),
                group_norm(trunk_out_ch),
                nn.ReLU(inplace=True),

                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

                # ---- half width (deeper than before) ----
                nn.Conv2d(trunk_out_ch, trunk_out_ch // 2, kernel_size=3, padding=1),
                group_norm(trunk_out_ch // 2),
                nn.ReLU(inplace=True),

                nn.Conv2d(trunk_out_ch // 2, trunk_out_ch // 2, kernel_size=3, padding=1),
                group_norm(trunk_out_ch // 2),
                nn.ReLU(inplace=True),

                nn.Conv2d(trunk_out_ch // 2, trunk_out_ch // 2, kernel_size=3, padding=1),
                group_norm(trunk_out_ch // 2),
                nn.ReLU(inplace=True),

                nn.Conv2d(trunk_out_ch // 2, trunk_out_ch // 2, kernel_size=3, padding=1),
                group_norm(trunk_out_ch // 2),
                nn.ReLU(inplace=True),

                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

                # ---- quarter width (extra depth) ----
                nn.Conv2d(trunk_out_ch // 2, trunk_out_ch // 4, kernel_size=3, padding=1),
                group_norm(trunk_out_ch // 4),
                nn.ReLU(inplace=True),

                nn.Conv2d(trunk_out_ch // 4, trunk_out_ch // 4, kernel_size=3, padding=1),
                group_norm(trunk_out_ch // 4),
                nn.ReLU(inplace=True),

                # ---- classifier ----
                nn.Conv2d(trunk_out_ch // 4, num_classes, kernel_size=3, padding=1),
            )
        else:
            raise ValueError(f"Unknown adaption_strategy: {adaption_strategy}")

        # Init the weights for new head:
        for m in self.new_head.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
        # Freeze the pretrained model; keep its reconstruction layer for plots.
        self.generators_final_layer = self.generator.final_layer
        self.generator.final_layer = nn.Identity()
        for p in self.generator.parameters():
            p.requires_grad = False
        for p in self.generators_final_layer.parameters():
            p.requires_grad = False
        self.generator.eval()
        self.num_classes = num_classes

    def train(self, mode: bool = True):
        super().train(mode)
        self.generator.eval()  # the frozen part always stays in eval mode
        return self

    def trainable_state_dict(self):
        """Only the task head (what fine-tuning changes)."""
        return {k: v for k, v in self.state_dict().items() if k.startswith("new_head.")}

    def forward(self, timestamps, x0, y0, region_idx):
        with torch.cuda.amp.autocast(True):
            features = self.generator.forward_features(timestamps, x0, y0, region_idx, mosaic_width=10980)
            reconstruction = self.generators_final_layer(features)
            out = self.new_head(features)
            out = self.final_activation(out)
        return reconstruction, out
