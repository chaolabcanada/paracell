import os
import logging
from datetime import datetime
import torch
from cellpose import train, models
from paracell.three_channel_training.config import Config
from paracell.three_channel_training import fprocess, trainer

def run_train_model(config: Config) -> None:
    ### BEGIN CELLPOSE TRAINING SCRIPT ###
    # Infer cellpose settings from config - channel settings and model name
    curr_time = datetime.now().strftime("%d_%m_%Y-%H-%M-%S")
    curr_model_name = f"{config.cellpose.model_name}_{curr_time}"
    curr_chan_raw = config.cellpose.channels_mode

    if curr_chan_raw == 0:
        # ALWAYS RECOMMENDED - OTHERS ARE DEPRECATED
        curr_channels = None
        curr_nchan = 3
    elif curr_chan_raw == 1:
        curr_channels = [2, 1]
        curr_nchan = 2
    else:
        curr_channels = [0, 1, 2]
        curr_nchan = 3

    # Setup logger and tensorboard writer
    train_messages = []
    writer = torch.utils.tensorboard.SummaryWriter(
        log_dir=os.path.join(config.tensorboard_dir, curr_model_name)
    )
    logger = logging.getLogger(train.__name__)
    logger.setLevel(logging.INFO)
    handler = trainer.TrainsegLogHandler(train_messages, writer)
    logger.addHandler(handler)
    # # TODO: UNCOMMENT THIS and remove below.
    curr_filter = trainer.TrainsegLogFilter()
    logger.addFilter(curr_filter)

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(
        fmt="{asctime}: {message}",
        style="{",
        datefmt="%H:%M:%S"
    ))
    logger.addHandler(handler)

    # Get train and test files
    train_files = []
    train_labels_files = []
    test_files = []
    test_labels_files = []

    # Ensure all the train dirs exist.
    # Load config already adds the defaults.
    for run in config.runs:
        if not os.path.exists(run.train_dir):
            raise ValueError(f"Train directory does not exist for {run.plate_name}. Check if you ran preprocessing first.")
        if not os.path.exists(run.test_dir):
            raise ValueError(f"Test directory does not exist for {run.plate_name}. Check if you ran preprocessing first.")

        # Get matching image-label pairs for training and testing in all directories
        curr_train_files, curr_train_labels_files = fprocess.get_image_label_pairs(
            run.train_dir
        )
        curr_test_files, curr_test_labels_files = fprocess.get_image_label_pairs(
            run.test_dir
        )

        # Append to main lists
        train_files.extend(curr_train_files)
        train_labels_files.extend(curr_train_labels_files)
        test_files.extend(curr_test_files)
        test_labels_files.extend(curr_test_labels_files)

    print(f"TRAIN FILES: {len(train_files)}, TRAIN LABELS: {len(train_labels_files)}, TEST FILES: {len(test_files)}, TEST LABELS: {len(test_labels_files)}")
    # logger.info(
    #     "TRAIN FILES: %d, TRAIN LABELS: %d, TEST FILES: %d, TEST LABELS: %d" %
    #     len(train_files) % len(train_labels_files) % len(test_files) % len(test_labels_files)
    # )

    # train cellpose model
    model = models.CellposeModel(
        model_type=None, gpu=True, nchan=curr_nchan,
        diam_mean=config.cellpose.diam_mean,
        pretrained_model=config.cellpose.pretrained_model
    )  # normally, model_type = 'cyto3'

    train_path, X, y, lbl = train.train_seg(
        model.net,
        min_train_masks=config.cellpose.min_train_masks,
        train_files=train_files,
        train_labels_files=train_labels_files,
        test_files=test_files,
        test_labels_files=test_labels_files,
        channels=curr_channels,
        channel_axis=-1,
        batch_size=16,
        normalize=True,
        weight_decay=1e-4,
        SGD=True,
        # Allowing resize results in poor pref when
        # all the size of the cell diameters are correct.
        rescale=False,
        learning_rate=config.cellpose.learning_rate,
        n_epochs=config.cellpose.n_epochs,
        save_every=config.cellpose.save_every,
        save_path=config.cellpose.model_save_path,
        model_name=curr_model_name,
        nchan=curr_nchan,
        cellpose_model=model,
        test_dir=config.runs[0].test_dir,
        tensorboard=writer
    )
