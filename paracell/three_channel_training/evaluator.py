from cellpose.models import CellposeModel
import paracell.three_channel_training.fprocess as fprocess
import cv2
import numpy as np
import cellpose


def _evaluate(
    model_path: str,
    test_directory: str,
    cellpose_channels: int = 0,
    model_diameter: int = 100,
    iou_threshold: float = 0.5,
):
    """Evaluate Cellpose segmentation model based on ground truth masks."""

    # get lists of corresponding images and ground truth masks

    # dict - {ap_at_thresh: [], tp: [], fp: [], fn: [] - each list index corresponds to the image index}
    image_stats = {"ap_at_thresh": [], "tp": [], "fp": [], "fn": []}

    cellpose_output_order = ["ap_at_thresh", "tp", "fp", "fn"]

    # get base path for both raw images and ground truth masks
    image_paths, label_paths = fprocess.get_image_label_pairs(test_directory)

    for img_path, label_path in zip(image_paths, label_paths):
        print(f"Current pair: {img_path}, {label_path}")
        # load ground truth mask from _seg.npy file
        data_dict = np.load(label_path, allow_pickle=True).item()
        gt_masks = data_dict["masks"]

        # load image
        merged_img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        merged_img = cv2.cvtColor(merged_img, cv2.COLOR_BGR2RGB)

        curr_chan_raw = cellpose_channels

        if curr_chan_raw == 0:
            # RECOMMENDED
            curr_channels = None
            curr_nchan = 3
        elif curr_chan_raw == 1:
            curr_channels = [2, 1]
            curr_nchan = 2
        else:
            curr_channels = [0, 1, 2]
            curr_nchan = 3

        eval_params = {
            "flow_threshold": 0.7,
            "cellprob_threshold": -3,
        }

        # perform inference with cellpose model
        if model_path == "default":
            model = CellposeModel(
                model_type="cyto2", gpu=True, diam_mean=model_diameter
            )
            pred_masks, _, _ = model.eval(
                merged_img,
                diameter=model_diameter,
                channels=[0, 1],
                flow_threshold=eval_params["flow_threshold"],
                cellprob_threshold=eval_params["cellprob_threshold"],
            )
        else:
            model = CellposeModel(
                pretrained_model=model_path,
                gpu=True,
                nchan=curr_nchan,
                diam_mean=model_diameter,
            )
            pred_masks, _, _ = model.eval(
                merged_img,
                diameter=model_diameter,
                channels=curr_channels,
                flow_threshold=eval_params["flow_threshold"],
                cellprob_threshold=eval_params["cellprob_threshold"],
            )

        # get cellpose metrics
        cellpose_metrics = cellpose.metrics.average_precision(
            masks_true=gt_masks, masks_pred=pred_masks, threshold=iou_threshold
        )

        # add to image_stats dict
        for x, x_label in zip(cellpose_metrics, cellpose_output_order):
            image_stats[x_label].append(x)

    tp = np.sum(image_stats["tp"])
    fp = np.sum(image_stats["fp"])
    fn = np.sum(image_stats["fn"])

    image_stats_summary = {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "AP (per image)": np.mean(image_stats["ap_at_thresh"]),
    }

    # Add AP calculation
    image_stats_summary["AP"] = image_stats_summary["TP"] / (
        image_stats_summary["TP"] + image_stats_summary["FP"]
    )

    # Add other calculated statistics
    image_stats_summary["recall"] = tp / (tp + fn)

    return image_stats, image_stats_summary

    """
    # TODO: This works - uncomment it once feature extraction is finished.
    
    # Calculate statistics per image or add up statistics
    # * Average precision
    # * Intersection over Union (IoU)
    stats_dict = {
        'TP', 'FP', 'FN'
    }

    # Load ground truth masks and images

    seg_inputs = []

    for im in merged_img_paths:
        seg_inputs.append(cv2.imread(im, cv2.IMREAD_UNCHANGED))

    # Perform inference on merged images
    masks, flows, styles = model.eval(
        seg_inputs,
        channels=self.channels,
        diameter=100,
        batch_size=8,
        channel_axis=self.channel_axis,
        normalize=True,
        **self.params
    )


    metric_functions: Dict[str, Callable] = {
        'average_precision': print,
        'iou': print
    }

    image_stats = []

    # Calculate Cellpose metrics
    for masks, gt_masks in zip(masks, gt_masks):
        mask_stat_dict = {}

        for metric_name, metric_func in metric_functions.items():
            mask_stat_dict[metric_name] = metric_func(masks, gt_masks)
        
        image_stats.append(mask_stat_dict)
    
    return image_stats



    # Perform inference on raw images


    # Compare predicted masks with ground truth masks
    # use Cellpose metrics class to do so


    pass
    """
