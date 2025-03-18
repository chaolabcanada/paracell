import logging
import typer
import torch
from torch import optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.utils.tensorboard import SummaryWriter
from cellpose.models import CellposeModel

from paracell.segmentation.utils import collate_fn
from paracell.segmentation.config import get_config, CellposeTrainConfig
from paracell.segmentation.dataset import CellposeDataset
from paracell.segmentation.engine import checkpoint_model, train_one_epoch
# TODO: replace this with utils
from paracell.segmentation.train2 import gather_image_mask_paths

TRAIN_LOGGER_NAME = "train"
app = typer.Typer(pretty_exceptions_enable=False)

def get_lr_scheduler(
    optimizer: optim.Optimizer,
    epochs: int
) -> SequentialLR:
    """Creates a cosine annealing scheduler with linear warmup.

    The warm up period is the first 10 epochs, or less if the total
    number of epochs is less than 10. The epochs past 10 are the
    cosine annealing period.

    Args:
        optimizer (optim.Optimizer): The optimizer to use.
        epochs (int): The number of epochs to train for. Must be\
            greater than 0, but values larger than 10 are recommended.

    Returns:
        SequentialLR: The scheduler.
    """
    warmup_scheduler = LinearLR(optimizer, start_factor=0.05, total_iters=min(10, epochs))
    if epochs <= 10:
        return warmup_scheduler

    main_scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs - 10, 0))
    scheduler = SequentialLR(optimizer, [warmup_scheduler, main_scheduler], milestones=[10])

    return scheduler


def train_pipeline(config: CellposeTrainConfig):
    train_logger = logging.getLogger(TRAIN_LOGGER_NAME)

    # TODO: read the value from the config.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    train_logger.info(f"Using device: {device}")

    # 1) Create the training & validation datasets
    train_dataset = CellposeDataset(
        # TODO: Add the file ext support from config, along with resize and norm.
        *gather_image_mask_paths(
            config.paths.train_dir,
            config.paths.train_dir
        ),
        resize=None,
        normalize=True,
        test_mode=False
    )

    val_dataset = CellposeDataset(
        # TODO: Add the file ext support from config, along with resize and norm.
        *gather_image_mask_paths(
            config.paths.validation_dir,
            config.paths.validation_dir
        ),
        resize=None,
        normalize=True,
        test_mode=True
    )

    train_loader = DataLoader(
        train_dataset,
        # TODO Batch size, n_workers in config?
        batch_size=16,
        num_workers=8,
        shuffle=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        # TODO Batch size in config?
        batch_size=16,
        num_workers=8,
        shuffle=False,
        collate_fn=collate_fn
    )

    # 2) Build the Cellpose model
    #    We'll get its internal torch net for direct training.
    cp_model = CellposeModel(
        gpu=(device.type == "cuda"),
        # TODO: pretrained model from config.
        pretrained_model=None,
        nchan=3
    )
    net = cp_model.net.to(device)

    # 3) Setup an optimizer
    # optimizer = optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=1e-5) # was using this just coz
    optimizer = optim.SGD(net.parameters(), lr=config.training.learning_rate, momentum=0.9)
    scheduler = get_lr_scheduler(optimizer=optimizer, epochs=config.training.n_epochs)

    # 4) Setup a writer for tensorboard.
    writer = SummaryWriter(config.paths.tensorboard_dir)

    # 5) Train the model.
    last_checkpoint = None
    # TODO: maybe just make this 1, n_eph +1 and then use 1 based everywhere.
    for epoch in range(config.training.n_epochs):
        # Current lr of the epoch, it gets changed by scheduler.
        lr = scheduler.get_last_lr()[-1]
        train_one_epoch(cp_model, optimizer, scheduler, train_loader, writer, epoch, config.training.n_epochs)

        if (epoch+1) % config.training.save_every == 0:
            checkpoint_model(
                cp_model, config, val_loader,
                epoch+1, lr,
                writer
            )
            last_checkpoint = epoch+1

    # Ensure a final checkpoint on completion.
    if last_checkpoint != config.training.n_epochs:
        checkpoint_model(
            cp_model, config, val_loader,
            config.training.n_epochs, optimizer.param_groups[-1]["lr"],
            writer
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
