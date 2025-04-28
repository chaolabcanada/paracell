from typing import List, Tuple, Callable, Optional, Union
import sys
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from pycocotools.coco import COCO
from pycocotools import mask as mask_utils
from pycocotools.cocoeval import COCOeval
from cellpose.models import CellposeModel

from paracell.segmentation.dataset import CellposeDataset
from paracell.segmentation.utils import collate_fn, get_cell_probabilities, _loss_fn_seg


class HiddenPrints:
    """
    Context manager to suppress print statements.
    """
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout


def cellpose_masks_to_rles(masks: np.ndarray) -> List[dict]:
    """Convert cellpose masks to COCO RLE format.

    Precondition: There are no gaps between the mask ids.

    Args:
        masks(np.ndarray): Cellpose masks format.

    Returns:
        List[dict]: List of dictionaries containing the RLE encoded masks.
    """
    total_ids = masks.max()
    rles = []

    for i in range(1, total_ids+1):
        binary_mask = (masks == i).astype(np.uint8)
        binary_mask = np.asfortranarray(binary_mask)

        rle = mask_utils.encode(binary_mask)
        rles.append(rle)

    return rles


def _iou_properties(binary_mask: np.ndarray, iou_type: str) -> dict:
    """Calculates iou specific properties for a binary mask.

    Args:
        binary_mask(np.ndarray): A binary mask.
        iou_type(str): The type of iou to use. Only bbox and segm are supported.

    Returns:
        dict: The properties of the binary mask.
    """
    area = 0
    props = {}
    if iou_type == "segm":
        binary_mask = np.asfortranarray(binary_mask)
        rle = mask_utils.encode(binary_mask)
        area = mask_utils.area(rle)
        props["segmentation"] = rle
    elif iou_type == "bbox":
        rows = np.any(binary_mask, axis=1)
        cols = np.any(binary_mask, axis=0)
        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]

        # COCO format is [x, y, width, height]
        box = [float(x_min), float(y_min), float(x_max - x_min), float(y_max - y_min)]
        area = box[2] * box[3]
        props["bbox"] = box
    else:
        raise ValueError(f"Unsupported iou type: {iou_type}")

    props["area"] = area

    return props


def _binary_mask_to_annotation(binary_mask: np.ndarray, iou_type: str) -> dict:
    """Convert a binary mask to a COCO annotation.

    Args:
        binary_mask(np.ndarray): A binary mask.
        iou_type(str): The type of iou to use. Only bbox and segm are supported.

    Returns:
        dict: Dictionary with COCO annotation fields for a single object, including category,
        area, segmentation or bounding box, and iscrowd flag.
    """
    return {
        "category_id": 1,
        **_iou_properties(binary_mask, iou_type),
        "iscrowd": 0
    }


def _cellpose_masks_to_coco(masks: np.ndarray, image_id: int, annotation_start_id: int,
                            iou_type: str = "segm") -> Tuple[dict, dict]:
    """Convert cellpose masks to the coco dataset format.
    This includes the image and annotations.

    Args:
        masks(np.ndarray): A single mask in cellpose's format.
        image_id(int): Image id.
        annotation_start_id(int): The id of the first annotation.
        iou_type(str): The type of iou to use. Only bbox and segm are supported.

    Returns:
        Tuple[dict, dict]: coco image and annotation entry respectively.
    """
    # Image should be the same size as the mask
    image_dict = {
        "id": image_id,
        "width": masks.shape[1],
        "height": masks.shape[0]
    }
    annotations = []

    for i in range(0, masks.max()):
        pred_mask = (masks == (i+1)).astype(np.uint8)

        annotations.append({
            "id": annotation_start_id,
            "image_id": image_id,
            **_binary_mask_to_annotation(pred_mask, iou_type)
        })
        annotation_start_id += 1

    return image_dict, annotations


def pred_masks_to_annotations( pred_masks: np.ndarray, image_id: int,
                              flows: Optional[np.ndarray] = None, iou_type: str = "segm") -> List[dict]:
    """Convert predicted masks to COCO annotations.

    Args:
        pred_masks(np.ndarray): Single predicted mask in cellpose format.
        flows(np.ndarray, optional): Flow output of model.
        image_id(int): Image id.
        iou_type(str): The type of iou to use. Only bbox and segm are supported.

    Returns:
        List[dict]: COCO annotations. Note ids are not included.\
            It's expected that the ids will be assigned later.
    """
    annotations = []

    mask_count = pred_masks.max()

    if flows is None:
        cell_probabilities = np.ones(mask_count)
    else:
        cell_probabilities = get_cell_probabilities(pred_masks, flows[2])

    for i in range(0, mask_count):
        pred_mask = (pred_masks == (i+1)).astype(np.uint8)

        annotations.append({
            "image_id": image_id,
            "score": cell_probabilities[i],
            **_binary_mask_to_annotation(pred_mask, iou_type)
        })

    return annotations


def cellpose_dataset_to_coco(cellpose_dataset: CellposeDataset, iou_type: str = "segm") -> COCO:
    """Convert the cellpose dataset to a COCO dataset.

    Args:
        cellpose_dataset(CellposeDataset): The cellpose dataset to convert. Must be in test mode.
        iou_type(str): The type of iou to use. This determines which properties are loaded.

    Returns:
        COCO: COCO dataset.
    """
    coco_dict = {
        "images": [],
        "annotations": [],
        "categories": [{
            "id": 1,
            "name": "cell"
        }]
    }

    dataloader = DataLoader(cellpose_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    for images, targets in iter(dataloader):
        for image, target in zip(images, targets):
            image_dict, annotations = _cellpose_masks_to_coco(
                target["mask"], target["image_id"],
                len(coco_dict["annotations"]), iou_type
            )
            coco_dict["images"].append(image_dict)
            coco_dict["annotations"].extend(annotations)

    with HiddenPrints():
        coco_ds = COCO()
        coco_ds.dataset = coco_dict
        coco_ds.createIndex()

    return coco_ds


def eval_results_from_coco(coco_eval_stats: np.ndarray) -> dict:
    """Convert COCOeval results to a dictionary.

    Args:
        coco_eval_stats(np.ndarray): Cocoeval's stats property.

    Returns:
        dict: Mapping between metric name and value.
    """
    eval_results = {}

    STATS_NAMES = [
        "AP",   # Average Precision (AP) @ IoU=0.50:0.95 (primary challenge metric)
        "AP50", # AP @ IoU=0.50
        "AP75", # AP @ IoU=0.75
        "APs",  # AP for small objects
        "APm",  # AP for medium objects
        "APl",  # AP for large objects
        "AR1",  # Average Recall (AR) @ 1 detection per image
        "AR10", # AR @ 10 detections per image
        "AR100",# AR @ 100 detections per image
        "ARs",  # AR for small objects
        "ARm",  # AR for medium objects
        "ARl"   # AR for large objects
    ]
    eval_results = {
        name: coco_eval_stats[i] for i, name in enumerate(STATS_NAMES)
    }

    return eval_results


def coco_eval_to_results(coco_eval: COCOeval) -> dict:
    """Convert COCOeval after evaluating, to a dictionary of results.

    Args:
        coco_eval(COCOeval): COCOeval object.

    Returns:
        dict: Mapping between metric name and value.
    """
    with HiddenPrints():
        coco_eval.accumulate()
    coco_eval.summarize()

    return eval_results_from_coco(coco_eval.stats)


GetPredictionsType = Callable[
    [Tuple[np.ndarray, ...], Tuple[dict, ...]],
    List[dict]
]


def evaluate( dataloader: DataLoader[CellposeDataset], get_predictions: GetPredictionsType,
             iou_type: str, coco_ds: Optional[COCO] = None) -> Union[COCOeval, dict]:
    """Evaluate a generic model on the cellpose dataset.

    Args:
        dataloader(DataLoader[CellposeDataset]): The dataloader of the cellpose dataset.
        get_predictions(GetPredictionsType): A function that takes an image and a target\
            and returns a dictionary of predictions, in the cellpose format. id on are\
            optional for the annotations, and will be reassigned.
        iou_type(str): The type of iou to use. Only bbox and segm are supported.
        coco_ds(COCO, optional): The coco dataset to evaluate on. If not provided,\
            the dataloder's dataset will be converted to coco format.

    Returns:
        COCOeval | dict: The evaluator after calling evaluate, or a dictionary of\
            results if the evaluator is not available.
    """
    if coco_ds is None:
        coco_ds = cellpose_dataset_to_coco(dataloader.dataset, iou_type)

    # Run model inference
    predictions = []
    for images, targets in iter(dataloader):
        coco_preds = get_predictions(images, targets)

        # Reassign ids, to ensure they're all unique.
        for i in range(len(coco_preds)):
            coco_preds[i]["id"] = len(predictions) + i

        predictions.extend(coco_preds)

    # No predictions, but there aren't supposed to be any.
    if not coco_ds.dataset["annotations"] and not predictions:
        return eval_results_from_coco(np.full(12, 1.0))

    # No predictions, but there are supposed to be some.
    if not predictions:
        return eval_results_from_coco(np.full(12, 0.0))

    with HiddenPrints():
        coco_dt = coco_ds.loadRes(predictions)

        coco_eval = COCOeval(coco_ds, coco_dt, iou_type)
        coco_eval.evaluate()
    return coco_eval


def evaluate_cellpose_model( dataloader: DataLoader[CellposeDataset], model: Optional[CellposeModel] = None,
                            model_path: Optional[str] = None, coco_ds: Optional[COCO] = None, img_diam: int = 30,
                            iou_type: str = "segm", include_loss: bool = False) -> Tuple[Union[COCOeval, dict], float]:
    """Evaluate a Cellpose model, either using an existing instance or by
    loading from disk.

    Note: Due to tiling, the loss computed may be slightly different\
        compared to that of the training loop.

    Args:
        dataloader(DataLoader[CellposeDataset]): The dataloader of the cellpose dataset.
            The underlying dataset needs to be in test mode, without image transforms.
        model: (optional) a pre-loaded CellposeModel instance.
        model_path: (optional) path to a checkpoint to load if user wants to evaluate a pretrained model.
        coco_ds(COCO, optional): COCO dataset loaded from dataloader.
        img_diam(int): Median cell diamater of the cells in the images.
        iou_type(str): The type of iou to use. Only bbox and segm are supported.
        include_loss(bool): Whether to include the loss in the evaluation results.

    Returns:
        Tuple[COCOeval | dict, float]: The evaluator or dictionary, and the loss.\
            Loss is nan if there are no predictions or if not requested.
    """

    if model is None:
        if model_path is None:
            raise ValueError("Must provide either a `model` instance or a `model_path` to load from.")
        # load from checkpoint
        model = CellposeModel(pretrained_model=model_path, nchan=3)

    test_loss_total = 0
    test_image_count = 0

    def get_predictions(images, targets):
        nonlocal test_loss_total
        nonlocal test_image_count

        pred_masks, flows, styles = model.eval(
            list(images),
            channels=None,
            diameter=img_diam,
            batch_size=8,
            channel_axis=-1,
            normalize=True,
            flow_threshold=0.7,
            cellprob_threshold=-3
        )

        # compute loss if requested
        if include_loss:
            # Compute losses per image. It's possible images aren't
            # the same size.
            for flow, target in zip(flows, targets):
                gt_flows = target["flows"]
                # Cellpose flows: [0]=Y flow, [1]=X flow, [2]=CellProb
                pred_flows = np.dstack([
                    flow[1][0],  # Y flow
                    flow[1][1],  # X flow
                    flow[2]      # CellProb
                ]).transpose(2, 0, 1)
                pred_flows = torch.from_numpy(pred_flows).to(model.device)

                # Pred/gt flows are [C, H, W], need to add a batch dimension
                pred_flows = pred_flows.unsqueeze(0)
                gt_flows = np.expand_dims(gt_flows, axis=0)
                gt_flows = torch.from_numpy(gt_flows)

                test_loss_total += _loss_fn_seg(gt_flows, pred_flows, model.device)
                test_image_count += 1

        annotations = []

        for pred_mask, flow, target in zip(pred_masks, flows, targets):
            image_annotations = pred_masks_to_annotations(
                pred_mask, target["image_id"],
                flow,
                iou_type
            )
            annotations.extend(image_annotations)

        return annotations

    evaluator = evaluate(dataloader, get_predictions, iou_type, coco_ds)

    loss = float("nan")
    if include_loss and test_image_count > 0:
        loss = (test_loss_total / test_image_count)

    return evaluator, loss
