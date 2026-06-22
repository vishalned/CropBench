import torch
_original_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = _patched_load

import hydra
from omegaconf import DictConfig, OmegaConf
from loguru import logger
from sys import stdout
from cropbench.training import train_naive, train_nn, train_fm, train_walk_forward

model_mapping = {
    "naive": train_naive,
    "lightning_fm": train_fm,
    "lightning_nn": train_nn,
    "walk_forward": train_walk_forward,
}


@hydra.main(config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    # remove any existing log handlers
    logger.remove()
    logger.add(stdout, level=str(cfg.log_level))

    logger.info(f"Starting training entrypoint for {cfg.trainer.type} trainer")
    logger.info("Full config:\n{}", OmegaConf.to_yaml(cfg))

    model_mapping[cfg.trainer.type](cfg)


if __name__ == "__main__":
    main()
