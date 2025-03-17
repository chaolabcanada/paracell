import os
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from cellpose.models import CellposeModel
from paracell.segmentation.config import CellposeTrainConfig
from paracell.segmentation.eval import evaluate_cellpose_model


def train_one_epoch(model: CellposeModel, optimizer, train_loader, writer):
    pass


def checkpoint_model(
    model: CellposeModel,
    config: CellposeTrainConfig,
    dataloader: DataLoader,
    epoch: int,
    learning_rate: float,
    writer: SummaryWriter
) -> None:
    """Save a checkpoint of the model and runs eval
    on the checkpoint intervals.

    Args:
        model (CellposeModel): The model to save.
        config (CellposeTrainConfig): The training configuration.
        epoch (int): Epoch, starting from 1.
    """
    if epoch % config.training.save_every != 0:
        return

    save_dir = os.path.join(config.paths.model_save_path, config.model.model_name)
    os.makedirs(save_dir, exist_ok=True)

    # Save model.
    save_path = os.path.join(
        save_dir,
        f"{config.model.model_name}_epoch_{epoch}.pt"
    )
    model.net.save_model(save_path)

    # Eval and save to tensorboard.
    eval_results = evaluate_cellpose_model(
        model, dataloader, int(model.net.diam_mean), include_loss=True
    )
    # Put all types of precision, recall, loss and LR on 4 separate plots.
    writer.add_scalars(
        "precision",
        {stat: eval_results[stat] for stat in eval_results.keys()
         if stat.startswith("AP")},
        epoch
    )
    writer.add_scalars(
        "recall",
        {stat: eval_results[stat] for stat in eval_results.keys()
         if stat.startswith("AR")},
        epoch
    )
    writer.add_scalar("learning_rate", learning_rate, epoch)
    writer.add_scalars("loss", {
        "test": eval_results["loss"]
    }, epoch)
