"""LIANet pretraining entry point.

    python main.py +experiment=paper_mr/burnscars_joint
    python main.py +experiment=paper_mr/pastis_single tile=T31TFJ

See configs/pretrain.yaml for all options and the README for the paper runs.
"""
import os

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="configs", config_name="pretrain")
def main(config: DictConfig) -> None:
    # Restrict visible GPUs only when asked to; otherwise respect
    # CUDA_VISIBLE_DEVICES as set by the user or the scheduler (SLURM).
    # Must happen before torch initialises CUDA.
    if config.gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, config.gpus))

    from trainer import runDistributed
    runDistributed(config)


if __name__ == "__main__":
    main()
