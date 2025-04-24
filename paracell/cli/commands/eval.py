cmd_name = "eval"

def export_cmd(config_path: str, model_path: str):
    """Evaluate a saved Cellpose model using a provided config file."""
    import logging
    import os
    import json
    from torch.utils.data import DataLoader
    from torch.utils.tensorboard import SummaryWriter

    from paracell.segmentation.config import get_training_config
    from paracell.segmentation.dataset import CellposeDataset
    from paracell.segmentation.utils import (
        gather_image_mask_paths,
        collate_fn
    )
    from paracell.segmentation.engine import eval_checkpoint_model
    from paracell.segmentation.eval import cellpose_dataset_to_coco

    # 1) Logger
    logger = logging.getLogger("cellpose_eval")
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler())

    # 2) Load config
    config_path = os.path.abspath(config_path)
    if not os.path.exists(config_path):
        logger.error("Config file not found: %s", config_path)
        return
    config = get_training_config(config_path)

    # 3) Build validation DataLoader
    val_imgs, val_masks = gather_image_mask_paths(
        config.paths.validation_dir,
        config.paths.validation_dir,
        config.paths.image_suffix,
        config.paths.mask_suffix
    )
    val_dataset = CellposeDataset(
        val_imgs,
        val_masks,
        resize=config.training.resize,
        normalize=config.training.normalize,
        test_mode=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        num_workers=config.training.n_workers,
        shuffle=False,
        collate_fn=collate_fn
    )

    # 4) Build COCO index once
    coco_ds = cellpose_dataset_to_coco(val_dataset)

    # 5) from training
    from cellpose.models import CellposeModel
    device_gpu = (config.training.device.lower().startswith("cuda"))
    cp_model = CellposeModel(
        gpu=device_gpu,
        pretrained_model=model_path,
        nchan=getattr(config.model, "nchan", 3)
    )

    # 6) required by eval_checkpoint_model
    tb_logdir = os.path.join(os.path.dirname(model_path), "eval_tensorboard")
    writer = SummaryWriter(tb_logdir)

    # 7) Run evaluation via engine.eval_checkpoint_model
    eval_results = eval_checkpoint_model(
        model=cp_model,
        dataloader=val_loader,
        coco_ds=coco_ds,
        learning_rate=config.training.learning_rate,
        writer=writer,
        epoch=0
    )
    writer.close()

    logger.info("=== COCO evaluation results ===")
    logger.info(json.dumps(eval_results, indent=2))
