import logging

import torch
from cellpose.models import CellposeModel
from pycocotools.coco import COCO
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from paracell.segmentation import utils
from paracell.segmentation.dataset import CellposeDataset
from paracell.segmentation.eval import coco_eval_to_results, evaluate_cellpose_model

train_logger = logging.getLogger("cellpose_train")


def train_one_epoch(model, optimizer, scheduler, train_loader, writer, epoch, n_epochs, device):
    """
    Runs one epoch of training.

    Args:
        model (nn.Module): The Cellpose model (or just its net).
        optimizer (torch.optim.Optimizer): Optimizer for training.
        scheduler (torch.optim.lr_scheduler): Learning rate scheduler.
        train_loader (DataLoader): Dataloader for training data.
        writer (SummaryWriter): TensorBoard writer.
        epoch (int): Current epoch starting at 1.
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
        lbl = utils.build_lbl_tensor(targets)

        # Compute loss
        loss = utils._loss_fn_seg(lbl, preds, device)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        epoch_loss += loss.item()

    # Compute average loss
    avg_loss = epoch_loss / len(train_loader)
    train_logger.info(f"Epoch [{epoch}/{n_epochs}] => Train Loss: {avg_loss:.4f}")

    # Log loss to TensorBoard
    writer.add_scalars("loss", {"train": avg_loss}, epoch)

    return avg_loss


def eval_checkpoint_model(
    model: CellposeModel,
    dataloader: DataLoader[CellposeDataset],
    coco_ds: COCO,
    learning_rate: float,
    writer: SummaryWriter,
    epoch: int,
) -> dict:
    """Runs eval on the model and saves to tensorboard.

    Args:
        model (CellposeModel): The model to evaluate.
        dataloader (DataLoader): Dataloader for validation set,\
            with test mode enabled.
        coco_ds (COCO): COCO dataset created from the dataloader.
        learning_rate (float): Learning rate at the start of the\
            epoch.
        writer (SummaryWriter): Writer for AP, AR, loss and LR.
        epoch (int): One based epoch number.

    Returns:
        dict: Evaluation results.
    """
    # Eval and save to tensorboard.
    evaluator, loss = evaluate_cellpose_model(
        dataloader,
        model=model,
        coco_ds=coco_ds,
        img_diam=int(model.net.diam_mean),
        include_loss=True,
    )
    if isinstance(evaluator, dict):
        eval_results = evaluator
    else:
        eval_results = coco_eval_to_results(evaluator)
    # Put all types of precision, recall, loss and LR on 4 separate plots.
    writer.add_scalars(
        "precision",
        {stat: eval_results[stat] for stat in eval_results.keys() if stat.startswith("AP")},
        epoch,
    )
    writer.add_scalars(
        "recall",
        {stat: eval_results[stat] for stat in eval_results.keys() if stat.startswith("AR")},
        epoch,
    )
    writer.add_scalar("learning_rate", learning_rate, epoch)
    writer.add_scalars("loss", {"test": loss}, epoch)

    # Log a short summary.
    if train_logger.isEnabledFor(logging.INFO):
        STATS = ["AP", "AP50", "AP75", "AR100", "AR10"]
        train_logger.info("Short eval summary:")
        for stat in STATS:
            train_logger.info("  %s: %f", stat, eval_results[stat])

    return eval_results
