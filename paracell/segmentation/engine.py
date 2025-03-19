import os
import torch
import utils
import logging
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from cellpose.models import CellposeModel
from paracell.segmentation.config import CellposeTrainConfig
from paracell.segmentation.eval import evaluate_cellpose_model, coco_eval_to_results
from paracell.segmentation.dataset import CellposeDataset

train_logger = logging.getLogger(__name__)

# def train_one_epoch(model: CellposeModel, optimizer, train_loader, writer):
#     pass

# bleh
def train_one_epoch(model, optimizer, scheduler, train_loader, writer, epoch, n_epochs, device):
    """
    Runs one epoch of training.

    Args:
        model (nn.Module): The Cellpose model (or just its net).
        optimizer (torch.optim.Optimizer): Optimizer for training.
        scheduler (torch.optim.lr_scheduler): Learning rate scheduler.
        train_loader (DataLoader): Dataloader for training data.
        writer (SummaryWriter): TensorBoard writer.
        epoch (int): The current epoch number.
        n_epochs (int): Total number of epochs.
        device (torch.device): The device to run training on.
    
    Returns:
        float: The average loss for this epoch.
    """
    model.train()  # Set model to training mode
    epoch_loss = 0.0

    for images, targets in train_loader:
        # Convert images to batch tensor => shape (B, C, H, W)
        batch_imgs = torch.stack(images, dim=0).to(device)

        # Forward pass through model
        preds_tuple = model(batch_imgs)
        preds = preds_tuple[0] if isinstance(preds_tuple, tuple) else preds_tuple

        # Build ground-truth label tensor for loss calculation
        lbl_np = utils.build_lbl_np(targets)

        # Compute loss
        loss = utils._loss_fn_seg(lbl_np, preds, device)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        epoch_loss += loss.item()

    # Compute average loss
    avg_loss = epoch_loss / len(train_loader)
    train_logger.info(f"Epoch [{epoch+1}/{n_epochs}] => Train Loss: {avg_loss:.4f}")

    # Log loss to TensorBoard
    writer.add_scalar("Train Loss", avg_loss, epoch) # TODO: change this to add_scalars

    return avg_loss


def checkpoint_model(
    model: CellposeModel,
    save_path: str,
    dataloader: DataLoader[CellposeDataset],
    save_path: str,
    dataloader: DataLoader[CellposeDataset],
    learning_rate: float,
    writer: SummaryWriter,
    epoch: int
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
    print(save_path)
    model.net.save_model(save_path)

    # Eval and save to tensorboard.
    evaluator, loss = evaluate_cellpose_model(
    evaluator, loss = evaluate_cellpose_model(
        model, dataloader, int(model.net.diam_mean), include_loss=True
    )
    if isinstance(evaluator, dict):
        eval_results = evaluator
    else:
        eval_results = coco_eval_to_results(evaluator)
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
        "test": loss
    }, epoch)