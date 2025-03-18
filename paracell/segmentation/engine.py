import os
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from cellpose.models import CellposeModel
from paracell.segmentation.eval import evaluate_cellpose_model, coco_eval_to_results
from paracell.segmentation.dataset import CellposeDataset


def train_one_epoch(model: CellposeModel, optimizer, train_loader, writer):
    pass


def checkpoint_model(
    model: CellposeModel,
    save_path: str,
    dataloader: DataLoader[CellposeDataset],
    learning_rate: float,
    writer: SummaryWriter,
    epoch: int
) -> None:
    """Save a checkpoint of the model and runs eval
    on the checkpoint intervals.

    Args:
        model (CellposeModel): The model to save.
        save_path (str): File path to save this epoch model.
        dataloader (DataLoader): Dataloader for validation set,\
            with test mode enabled.
        learning_rate (float): Learning rate at the start of the\
            epoch.
        writer (SummaryWriter): Writer for AP, AR, loss and LR.
        epoch (int): One based epoch number.
    """
    model.net.save_model(save_path)

    # Eval and save to tensorboard.
    evaluator, loss = evaluate_cellpose_model(
        model, dataloader, int(model.net.diam_mean), include_loss=True
    )
    if isinstance(evaluator, dict):
        eval_results = evaluator
    else:
        eval_results = coco_eval_to_results(evaluator)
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
        "test": loss
    }, epoch)
