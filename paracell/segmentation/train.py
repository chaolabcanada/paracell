import logging
import os
import os
import typer
import torch
from torch import optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.utils.tensorboard import SummaryWriter
from cellpose.models import CellposeModel

from paracell.segmentation.utils import collate_fn, gather_image_mask_paths, get_lr_scheduler
from paracell.segmentation.config import get_config, CellposeTrainConfig
from paracell.segmentation.dataset import CellposeDataset
from paracell.segmentation.engine import checkpoint_model, train_one_epoch

TRAIN_LOGGER_NAME = "train"
app = typer.Typer(pretty_exceptions_enable=False)


def train_pipeline(config: CellposeTrainConfig):
    train_logger = logging.getLogger(TRAIN_LOGGER_NAME)

    device = torch.device(config.training.device)
    device = torch.device(config.training.device)

    train_logger.info(f"Using device: {device}")

    # 1) Create the training & validation datasets
    train_dataset = CellposeDataset(
        *gather_image_mask_paths(
            config.paths.train_dir,
            config.paths.train_dir,
            config.paths.image_suffix,
            config.paths.mask_suffix
            config.paths.train_dir,
            config.paths.image_suffix,
            config.paths.mask_suffix
        ),
        resize=config.training.resize,
        normalize=config.training.normalize,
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
            config.paths.validation_dir,
            config.paths.image_suffix,
            config.paths.mask_suffix
        ),
        resize=config.training.resize,
        normalize=config.training.normalize,
        resize=config.training.resize,
        normalize=config.training.normalize,
        test_mode=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        num_workers=config.training.n_workers,
        batch_size=config.training.batch_size,
        num_workers=config.training.n_workers,
        shuffle=True,
        collate_fn=collate_fn
    )
#blah
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        num_workers=config.training.n_workers,
        batch_size=config.training.batch_size,
        num_workers=config.training.n_workers,
        shuffle=False,
        collate_fn=collate_fn
    )

    # 2) Build the Cellpose model
    #    We'll get its internal torch net for direct training.
    cp_model = CellposeModel(
        gpu=(device.type == "cuda"),
        pretrained_model=config.model.pretrained_model_path,
        pretrained_model=config.model.pretrained_model_path,
        nchan=3
    )
    net = cp_model.net.to(device)

    # 3) Setup an optimizer
    # optimizer = optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=1e-5) # was using this just coz
    optimizer = optim.SGD(net.parameters(), lr=config.training.learning_rate, momentum=0.9)
    scheduler = get_lr_scheduler(optimizer=optimizer, epochs=config.training.n_epochs)

    # 4) Setup a writer for tensorboard.
    writer = SummaryWriter(config.paths.tensorboard_dir)

    # 5) Create the save directory.
    save_dir = os.path.join(config.paths.model_save_path, config.model.name)
    os.makedirs(save_dir, exist_ok=True)

    # 6) Train the model.
    # 5) Create the save directory.
    save_dir = os.path.join(config.paths.model_save_path, config.model.name)
    os.makedirs(save_dir, exist_ok=True)

    # 6) Train the model.
    # TODO: maybe just make this 1, n_eph +1 and then use 1 based everywhere.
    for epoch in range(config.training.n_epochs):
        # Save the lr at the start of the epoch.
        # Save the lr at the start of the epoch.
        lr = scheduler.get_last_lr()[-1]
        train_one_epoch(net, optimizer, scheduler, train_loader, writer, epoch, config.training.n_epochs, device)

        save_every = config.training.save_every
        epoch += 1 # convert to 1 based.

        # Save each checkpoint including the final one.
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
            checkpoint_model(
                cp_model, save_path, val_loader,
                lr, writer, epoch
            )
                cp_model, save_path, val_loader,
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