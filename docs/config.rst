Config Structure
================

.. _analysis_pipeline_config:

Pipeline
--------
Full Configuration Example
^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: yaml

   plate_name: example_plate
   plate_type: cell_painting
   image_dir: /path/to/raw/images
   output_dir: /path/to/save/analysis
   channels: [DNA, ER, RNA, AGP, Mito]
   save_analysis_mode: resume
   seg_override: false
   quality_control: true
   well_range: [0, null]
   n_workers: 8
   embedding_mode: single_cell
   fov_tile_grid: 2
   illumination_correction_config:
      use_illumcor: false
      illumcor_model_path: default
      illumcor_path: default
   segmentation_config:
      seg_backend: cellpose3
      channels: [AGP, DNA]
      seg_model_path: null
      save_compressed: true
      batch_size: 8
      load_workers: 2
      image_cell_diam: 100
   analyses:
      - Texture Analysis
      - Colocalization Analysis
      - Basic Shape Analysis
      - Intensity Analysis
      - Object Analysis
      - Compartment Analysis
      - OpenPhenom
      - DINOv3-ViT-L

.. _analysis_pipeline_config_fields:

Config Fields
^^^^^^^^^^^^^
- ``plate_name``: The name of the plate.
- ``plate_type``: ``chao_lab`` or ``cell_painting``.
- ``image_dir``: The directory containing the :doc:`raw microscopy images <dataset/raw_image_dir>`.
- ``output_dir``: The directory to save the analysis results. It has :doc:`this <dataset/pipeline_output>` format.
- ``channels``: A list of channels to analyze. These channels will be loaded for analysis. For cell painting datasets, these channels correspond to the w1, w2, ... ordering used in their images.
- ``save_analysis_mode``: ``resume``, ``append``, or ``overwrite``. Use ``resume`` to skip already-completed per-FOV Parquet checkpoints after an interruption, ``append`` to add new analyses to completed FOVs, or ``overwrite`` to recompute everything. See :ref:`the cli docs <append_vs_overwrite>` for details.
- ``seg_override``: If previously created seg files are to be overridden.
- ``quality_control``: Whether to run O(1)-RAM streaming quality control and aggregate per-FOV tables into ``all_cells.parquet`` and ``plate_cells.parquet``.
- ``well_range``: [start_well, end_well] to analyze. Uses python slice notation, and end_well is not included. Recommended to set to ``[0, null]`` to analyze all wells from first to last.
- ``n_workers``: Number of CPU worker processes for classical feature extraction.
- ``embedding_mode``: ``single_cell`` (default), ``fov`` (segmentation-free whole-field and tiled foundation embeddings), or ``both`` (multiscale single-cell plus FOV embeddings).
- ``fov_tile_grid``: Grid size for tiled whole-field extraction when ``embedding_mode`` is ``fov`` or ``both`` (default ``2`` for 2x2 tiling plus global view).
- ``fov_channel_mode``: ``bag_of_channels`` (default) or ``rgb_triplet`` (joint 3-plane pseudo-RGB for brightfield/DPC Z-stacks).
- ``fov_rgb_channels``: Optional 3-element channel ordering for ``rgb_triplet`` mode (e.g. ``[LowZBF, Brightfield, HighZBF]``).
- ``fov_include_global``: Include global FOV view alongside ``fov_tile_grid`` tiles (default ``true``).
- ``virtual_staining_config``: Optional block (disabled by default) for label-free brightfield to Virtual Cell Painting synthesis (``enabled``, ``checkpoint_path`` / ``hf_repo_id`` such as ``"nguyenldavid/paracell-virtual-cp"``, ``hf_filename`` defaulting to ``"virtual_cp_resnet34.safetensors"``, ``input_channels``, ``output_channels``, ``use_tie_dpc``, ``tile_mode`` [``quadrant`` | ``tiled_blend`` | ``full``], ``channel_strategy`` [``replace`` | ``append``], ``save_virtual_tiffs``).
- ``shard_idx`` / ``num_shards``: Optional deterministic FOV sharding parameters (default ``0`` / ``1``; typically passed via CLI flags ``--shard-idx`` and ``--num-shards``). See :doc:`hpc_slurm`.

.. _illumination_correction_config:

- ``illumination_correction_config``:
   - ``use_illumcor``: Whether to use illumination correction. Use if images aren't illumination corrected.
   - ``illumcor_model_path``: Recommended to use default.
   - ``illumcor_path``: Recommended to use default.

.. _segmentation_config:

- ``segmentation_config``:
   - ``seg_backend``: ``cellpose3`` (default) or ``cellpose_sam`` (Cellpose-SAM v4).
   - ``external_python``: Optional path to a Python binary with ``cellpose>=4`` installed, used only when ``seg_backend: cellpose_sam`` runs via the subprocess bridge.
   - ``channels``: Channels used by the Cellpose segmentor, as expected in that order. The two channel cyto3 has the cytoplasm, then the nuclear channel. Whereas, most three channel models have the nuclear, cytoplasm, and then GFP channel.

   .. caution::

      The channel order depends on the Cellpose model, and should be double checked.

   - ``seg_model_path``: Path to the segmentation model, or ``null``. A three channel model is used when a path is provided. When the path is ``null``, cyto3 (two channel model) is used. More information about the three channel models can be found in the :ref:`three channel model section <three_channel_model_guide>` of the segmentation guide.
   - ``save_compressed``: Whether to save the segmentation in a compressed format.
   - ``batch_size``: The batch size to use for segmentation.
   - ``load_workers``: The number of workers to use for loading images.
   - ``image_cell_diam``: The diameter of cells per image in pixels. Used by the Cellpose model.
- ``analyses``: List of analyses to run. List of possible analyses are:
   - ``Texture Analysis``: Texture analysis of the cells.
   - ``Colocalization Analysis``: Colocalization analysis of the cells.
   - ``Basic Shape Analysis``: Basic shape analysis of the cells.
   - ``Intensity Analysis``: Analyzes intensity of channels of the cells.
   - ``Object Analysis``: Object analysis of the cells.
   - ``Compartment Analysis``: Compartment analysis of the cells.
   - ``OpenPhenom``: Recursion OpenPhenom channel-aggregated embeddings (384-D).
   - ``OpenPhenom (Channelwise)``: Per-channel OpenPhenom embeddings (1,920-D for 5 channels).
   - ``DINOv3-ViT-L``: Per-channel DINOv3-ViT-L/16 embeddings via ``timm``.
   - ``DINOv3-ViT-H+``: Per-channel DINOv3-ViT-H+/16 embeddings via ``timm``.
   - ``DINOv2-Reg4-ViT-L``: Per-channel DINOv2-Reg4-ViT-L/14 embeddings via ``timm``.
   - ``DINOv2``: DINOv2 deep feature analysis of the cells.
   - ``RGBDINOv2``: Deep feature using the coloured FOV images.

.. _training_script_config:

Training Script
---------------

Full Configuration Example
^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: yaml

   paths:
      train_dir: /path/to/train/data
      validation_dir: /path/to/validation/data
      model_save_path: /path/to/output
      image_suffix: .tif
      mask_suffix: _seg.npy
   model:
      name: 3ch_gfp
      cell_diameter: 30
      pretrained_model_path: null
   training:
      learning_rate: 0.1
      batch_size: 16
      n_epochs: 300
      normalize: true
      n_workers: 8
      save_every: 20
      eval_every: 5
      device: default
      early_stop: false
      early_stop_metric: "AP"
      early_stop_patience: 5
      early_stop_min_delta: 0.001

Config Fields
^^^^^^^^^^^^^
- ``paths``:
   - ``train_dir``: Directory containing the training data. Should have images and segs in the :doc:`three channel training format <dataset/training>`.
   - ``validation_dir``: Validation version of ``train_dir``.
   - ``model_save_path``: Directory to store the model. Model will be saved in ``model_save_path/model_name``. Note a number will be appended to the end if there are many folders with such a name. Data is saved in the :doc:`training output format <dataset/model>`.
   - ``image_suffix``: File ending of images. ``.tif`` recommended.
   - ``mask_suffix``: File ending of seg files. Only ``_seg.npy`` is supported currently.
- ``model``:
   - ``name``: Name of the model being trained.
   - ``cell_diameter``: Average cell diameter of the model, in pixels. Training and validation images should have the same sized cells.
   - ``pretrained_model_path``: Path to a pretrained Cellpose model. Use ``null`` to train from scratch.
- ``training``:
   - ``learning_rate``: Learning rate of the model.
   - ``batch_size``: Amount of images per batch.
   - ``n_epochs``: Amount of epochs to train for.
   - ``normalize``: If Cellpose normalization is to be applied. This turns the 1st and 99th percentile intensities into the new min/max values.
   - ``n_workers``: Amount of workers for loading.
   - ``save_every``: How often to save a checkpoint model.
   - ``eval_every``: How often to run COCO eval on the model.
   - ``device``: PyTorch device. Use ``default`` to automatically detect GPU or CPU.
   - ``early_stop``: Whether to do early stopping.
   - ``early_stop_metric``: Which metric to monitor (AP or AP50).
   - ``early_stop_patience``: How many evals with no improvement before stopping.
   - ``early_stop_min_delta``: Minimum increase to count as improvement.

.. note::

   Unless otherwise mentioned, the example parameters are the recommended ones.

.. _pseudolabelling_config:

Pseudolabelling
---------------

Full Configuration Example
^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: yaml

   default_missing_run_properties: true
   runs:
      - raw_image_path: /path/to/raw/images
        base_path: /path/to/pseudolabel_outputs/plate_1/
         no_gfp_wells: [A2, B3]
         illumination_correction_config:
            use_illumcor: false
            illumcor_model_path: default
            illumcor_path: default
   channels:
      - DAPI
      - Cyan
      - FITC
   n_workers: 8
   no_gfp_threshold: 0.99
   segmentation_config:
      channels: [Cyan, DAPI]
      seg_model_path: null
      save_compressed: false
      batch_size: 8
      load_workers: 2
      image_cell_diam: 100
   file_processing:
      red_suffix: FITC
      green_suffix: Cyan
      blue_suffix: DAPI
      train_split: 0.8
      test_split: 0.1
      holdout_split: 0.1
      save_cl_flows: true
      save_gui_data: false

Config Fields
^^^^^^^^^^^^^

- ``default_missing_run_properties``: If missing properties in the config should be set to their default values. All the parameters below marked as optional can be omitted.
- ``runs``: List of plates to be pseudolabelled. For each plate, the properties are
   - ``raw_image_path``: Path to the raw microscopy images.
   - ``base_path``: Path to save the analysis outputs and the pseudolabels.
   - ``no_gfp_wells``: List of wells that are Pbase (do not contain GFP cells). At least one is required for pseudolabelling to work.
   - ``illumination_correction_config`` (Optional): Same as the :ref:`corresponding one <illumination_correction_config>` in the analysis pipeline. Defaults to illumination correction with paths in the illumcor folder.
- ``channels``: Channels to be loaded for segmentation, analysis, and filtering.
- ``n_workers``: Amount of multiprocessed threads.
- ``no_gfp_threshold``: Percentile of FITC intensity, inside the GFP wells, at which we consider cells to have GFP.
- ``segmentation_config``: Identical to the :ref:`corresponding one <segmentation_config>` in the analysis pipeline. Since this is GFP thresholding, the cyto3 two channel model should be used.
- ``file_processing``:
   - ``red_suffix``: Microscopy channel to map into the red colour channel of the merged images. The other suffix are similar.
   - ``green_suffix``
   - ``blue_suffix``
   - ``train_split``: Percentage of images to put inside the train folder. Float between 0 to 1. The test and holdout parameters are similar.
   - ``test_split``
   - ``holdout_split``
   - ``save_cl_flows``: If ``cl_computed_flows`` should be saved inside the filtered seg files. Enable this if you plan on training off the images.
   - ``save_gui_data``: If GUI data is to be stored. This is a cached copy of masks and contains the cell threshold values. Enable this if you plan on fine-tuning the images inside the modified cellpose GUI.

.. warning::

   It's recommended to have seg compression turned off, as there is limited support for compressed seg files in training and labelling.
