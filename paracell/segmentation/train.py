import logging
import os
from dataclasses import asdict
import typer
import yaml
import torch
from torch import optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.utils.tensorboard import SummaryWriter
from cellpose.models import CellposeModel

from paracell.segmentation.utils import collate_fn, gather_image_mask_paths, get_lr_scheduler, get_file_number, add_file_number
from paracell.segmentation.config import get_config, CellposeTrainConfig, save_config
from paracell.segmentation.dataset import CellposeDataset
from paracell.segmentation.eval import cellpose_dataset_to_coco
from paracell.segmentation.engine import eval_checkpoint_model, train_one_epoch
from paracell.segmentation.transforms import get_transform

TRAIN_LOGGER_NAME = "cellpose_train"
app = typer.Typer(pretty_exceptions_enable=False)


def train_pipeline(config: CellposeTrainConfig):
    train_logger = logging.getLogger(TRAIN_LOGGER_NAME)

    # 1) Create the save directory.
    dir_num = get_file_number(config.paths.model_save_path, config.model.name)
    save_dir = os.path.join(config.paths.model_save_path, add_file_number(config.model.name, dir_num, ""))
    os.makedirs(save_dir, exist_ok=True)

    # Copy over the yaml file.
    save_config(config, os.path.join(save_dir, "config.yaml"))

    train_logger.addHandler(logging.FileHandler(os.path.join(save_dir, "train.log")))
    train_logger.info("Saving into %s", save_dir)

    # 2) Set up
    device = torch.device(config.training.device)
    train_logger.info(f"Using device: {device}")

    # train_transforms = get_transform(train=True)
    # val_transforms = get_transform(train=False)

    # 3) Create the training & validation datasets
    train_dataset = CellposeDataset(
        *gather_image_mask_paths(
            config.paths.train_dir,
            config.paths.train_dir,
            config.paths.image_suffix,
            config.paths.mask_suffix
        ),
        resize=config.training.resize,
        normalize=config.training.normalize,
        test_mode=False
    )

    val_dataset = CellposeDataset(
        *gather_image_mask_paths(
            config.paths.validation_dir,
            config.paths.validation_dir,
            config.paths.image_suffix,
            config.paths.mask_suffix
        ),
        resize=config.training.resize,
        normalize=config.training.normalize,
        test_mode=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        num_workers=config.training.n_workers,
        shuffle=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        num_workers=config.training.n_workers,
        shuffle=False,
        collate_fn=collate_fn
    )

    train_logger.info("Train dataset size: %d. Test dataset size: %d", len(train_dataset), len(val_dataset))
    if len(train_dataset) == 0:
        train_logger.critical("No training data found. Cannot train model.")
        return

    if len(val_dataset) == 0:
        train_logger.warning("No validation data found. Cannot evaluate model.")

    # Prevent this from being reloaded each validation.
    coco_ds = cellpose_dataset_to_coco(val_dataset)

    # 4) Build the Cellpose model
    #    We'll get its internal torch net for direct training.
    cp_model = CellposeModel(
        gpu=(device.type == "cuda"),
        pretrained_model=config.model.pretrained_model_path,
        nchan=3
    )
    net = cp_model.net.to(device)

    # 5) Setup an optimizer
    # optimizer = optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=1e-5) # was using this just coz
    optimizer = optim.SGD(net.parameters(), lr=config.training.learning_rate, momentum=0.9)
    scheduler = get_lr_scheduler(optimizer=optimizer, epochs=config.training.n_epochs)
    train_logger.info("Optimizing with SGD for %d epochs. LR=%f", config.training.n_epochs, config.training.learning_rate)

    # 6) Setup a writer for tensorboard. Save tensorboard inside our model dir.
    writer = SummaryWriter(os.path.join(save_dir, "tensorboard"))

    # 7) Train the model.
    for epoch in range(1, config.training.n_epochs + 1):
        # Save the lr at the start of the epoch.
        lr = scheduler.get_last_lr()[-1]
        train_one_epoch(net, optimizer, scheduler, train_loader, writer, epoch, config.training.n_epochs, device)

        save_every = config.training.save_every
        # Save the model on checkpoint epochs.
        if epoch % save_every == 0 or epoch == config.training.n_epochs:
            # Name of model, with epoch for all but the final one.
            model_name = config.model.name
            if epoch != config.training.n_epochs:
                model_name += f"_epoch_{epoch}"
            model_name += ".pt"

            save_path = os.path.join(
                save_dir,
                model_name
            )

            cp_model.net.save_model(save_path)
        
        eval_every = config.training.eval_every
        # Evaluate the model on eval epochs.
        if (epoch % eval_every == 0) or (epoch == config.training.n_epochs): # replaced this to fix the issue
            train_logger.info("Evaluating model at the end of epoch %d...", epoch)
            eval_checkpoint_model(
                cp_model, val_loader, coco_ds,
                lr, writer, epoch
            )


@app.command("train")
def run_train(config_path: str):
    """Train a three channel Cellpose model.

    Args:
        config_path (str): The path to the config file.
    """

    # Set up logging.
    train_logger = logging.getLogger(TRAIN_LOGGER_NAME)
    train_logger.setLevel(logging.INFO)
    train_logger.addHandler(logging.StreamHandler())

    # Load config and train.
    config = get_config(config_path)
    train_pipeline(config)


if __name__ == "__main__":
    app()
