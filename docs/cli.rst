Command Line Interface
======================

After installing Paracell, run ``paracell --help`` in any terminal to view all commands, or ``paracell <command> --help`` for detailed flags.

Paracell supports two workflows that remain 100% compatible with each other:

- **Directory-first workflow**: point ``paracell inspect``, ``paracell init``, ``paracell run``, or ``paracell queue`` at any folder of microscopy images and let Paracell auto-detect wells, FOVs, and channels.
- **Config-first workflow**: run ``paracell analyze config.yaml`` directly against an explicit YAML file (see :ref:`analysis_pipeline_config`).

.. note::

   Arguments in square brackets (``[DIR]``) are optional; arguments in angle brackets (``<config>``) are required.
   Install ``pip install "paracell[cli]"`` (or ``"paracell[all]"``) for arrow-key interactive prompts via ``questionary``; without it, ``paracell init`` automatically falls back to numbered prompts.

Command Overview
----------------

.. list-table::
   :header-rows: 1
   :widths: 28 72
   :class: align-left

   * - Command
     - Purpose
   * - ``paracell inspect [DIR]``
     - Auto-detect microscopy format, wells, FOVs, channels, and local hardware/extras
   * - ``paracell init [DIR]``
     - Interactive wizard that inspects a folder and writes a runnable ``paracell.yaml``
   * - ``paracell run [DIR]``
     - Zero-config runner for any image directory or existing ``paracell.yaml``
   * - ``paracell queue <subcmd>``
     - Local SQLite multi-plate job queue, multi-GPU dispatcher, and Slurm array exporter
   * - ``paracell jobs``
     - Shortcut for ``paracell queue list``
   * - ``paracell analyze [config]``
     - Run segmentation, feature extraction, and QC aggregation from a YAML config
   * - ``paracell virtual-stain ...``
     - Train or run label-free brightfield to Virtual Cell Painting translation
   * - ``paracell train / eval / pseudolabel``
     - Fine-tune, evaluate, or build pseudolabeled training sets for 3-channel Cellpose models
   * - ``paracell clear / regenerate``
     - Clean intermediate files or repair/rename ``plate.json`` and ``_imdata.json`` metadata

.. _inspect_and_init_cli:

Auto-Discovery and Interactive Setup
------------------------------------

``paracell inspect`` scans a directory and identifies Chao Lab 3D Decon plates, Broad Cell Painting (5-channel and 8-channel CP+brightfield), Opera Phenix (``rXXcYYfZZ-chN``), delimited channel-suffix layouts (``<prefix>_<channel>.tif``), multi-page TIFF / RGB stacks, and flat single-channel folders.

``paracell init`` uses that detection to walk through channel ordering, workflow presets (``classical``, ``v3``, ``fov``, ``virtual_cp``, or ``custom``), vision foundation backbones, and segmentation backends, then writes a standard ``paracell.yaml`` compatible with ``paracell analyze``.

.. raw:: html

   <div class="paracell-cast-frame">
     <div class="paracell-cast-bar">
       <span class="paracell-cast-dot paracell-cast-dot--red"></span>
       <span class="paracell-cast-dot paracell-cast-dot--yellow"></span>
       <span class="paracell-cast-dot paracell-cast-dot--green"></span>
       <span class="paracell-cast-title">paracell inspect &amp; paracell init</span>
     </div>
     <div class="paracell-cast-player"
          data-cast-src="_static/casts/inspect-init.cast"
          data-poster="npt:0:02.8"
          data-rows="26"></div>
   </div>

.. code-block:: bash

   # Inspect layout, channels, and local GPU/extras (add --json for scripts)
   paracell inspect ./plates/plate_01
   paracell inspect ./plates/plate_01 --json

   # Launch the interactive configuration wizard
   paracell init ./plates/plate_01

   # Non-interactive config generation from a preset
   paracell init ./plates/plate_01 --preset v3 --yes

.. list-table::
   :header-rows: 1
   :widths: 30 70
   :class: align-left

   * - Flag (``init``)
     - Description
   * - ``--preset, -p <name>``
     - Preset workflow: ``classical``, ``v3``, ``fov``, or ``virtual_cp``
   * - ``--config-out, -o <path>``
     - Destination YAML path (defaults to ``<image_dir>/paracell.yaml``)
   * - ``--output-dir <path>``
     - Directory where analysis outputs will be written
   * - ``--yes, -y``
     - Accept auto-detected defaults without prompting
   * - ``--run``
     - Immediately execute the generated config after saving
   * - ``--plain``
     - Use plain numbered prompts instead of ``questionary`` arrow-key menus

.. _run_cli:

Zero-Config Directory Execution
-------------------------------

``paracell run`` runs directly on any image directory without writing a YAML file first. If ``paracell.yaml`` already exists inside the directory (or you pass a YAML file directly), it uses that config and still honors ``--out``, ``--overwrite``, and sharding flags.

.. raw:: html

   <div class="paracell-cast-frame">
     <div class="paracell-cast-bar">
       <span class="paracell-cast-dot paracell-cast-dot--red"></span>
       <span class="paracell-cast-dot paracell-cast-dot--yellow"></span>
       <span class="paracell-cast-dot paracell-cast-dot--green"></span>
       <span class="paracell-cast-title">paracell run --dry-run</span>
     </div>
     <div class="paracell-cast-player"
          data-cast-src="_static/casts/run-plate.cast"
          data-poster="npt:0:04"
          data-rows="26"></div>
   </div>

.. code-block:: bash

   # Preview the resolved execution plan without writing files
   paracell run ./plates/plate_01 --preset fov --backbone DINOv3-ViT-L --dry-run

   # Run immediately without confirmation prompt
   paracell run ./plates/plate_01 --preset v3 --out ./outputs/plate_01 --yes

   # Override channel names for generic multi-page TIFFs or Opera Phenix exports
   paracell run ./phenix_plate --channels DNA,ER,RNA,AGP,Mito --yes

   # Run a single deterministic shard on multi-GPU nodes
   paracell run ./plates/plate_01 --shard-idx 0 --num-shards 4 --yes

.. _queue_cli:

Job Queue and Slurm Export
--------------------------

For multi-plate screens, ``paracell queue`` maintains a local SQLite queue (default ``~/.paracell/queue/jobs.db``, overridable via ``PARACELL_QUEUE_DIR`` or ``--queue-dir``) with zero external daemons. Jobs can be dispatched locally across multiple GPUs (``CUDA_VISIBLE_DEVICES``) or exported directly into a Slurm job-array ``.sbatch`` script.

.. raw:: html

   <div class="paracell-cast-frame">
     <div class="paracell-cast-bar">
       <span class="paracell-cast-dot paracell-cast-dot--red"></span>
       <span class="paracell-cast-dot paracell-cast-dot--yellow"></span>
       <span class="paracell-cast-dot paracell-cast-dot--green"></span>
       <span class="paracell-cast-title">paracell queue &amp; paracell jobs</span>
     </div>
     <div class="paracell-cast-player"
          data-cast-src="_static/casts/queue-jobs.cast"
          data-poster="npt:0:07"
          data-rows="26"></div>
   </div>

.. code-block:: bash

   # Enqueue all matching plates, splitting each into 2 deterministic shards
   paracell queue add "plates/plate_*" --preset fov --shards 2

   # Check job status and FOV progress
   paracell jobs

   # Execute queued jobs across GPUs 0 and 1 in parallel
   paracell queue start --gpus 0,1

   # Inspect logs, retry failures, cancel, or clean history
   paracell queue logs 1 --follow
   paracell queue retry --all-failed
   paracell queue cancel 3
   paracell queue clear

   # Or export queued jobs to a Slurm job-array script instead of running locally
   paracell queue slurm --out run_screen.sbatch --partition gpu --gpus-per-task 1
   sbatch run_screen.sbatch

.. list-table::
   :header-rows: 1
   :widths: 30 70
   :class: align-left

   * - Subcommand
     - Description
   * - ``queue add <targets...>``
     - Enqueue one or more directories, YAML configs, or globs (supports ``--preset``, ``--backbone``, ``--mode``, ``--shards``, ``--out-root``)
   * - ``queue list`` / ``jobs``
     - Render job status, GPU assignment, completed FOV count, and elapsed time (supports ``--status`` and ``--json``)
   * - ``queue start``
     - Dispatch queued jobs across ``--gpus 0,1,...`` or ``--workers N`` with per-job log files
   * - ``queue logs <id>``
     - Print trailing log lines for a job (add ``--follow`` to stream a running job)
   * - ``queue retry [id]``
     - Re-queue a failed/cancelled job or ``--all-failed``
   * - ``queue cancel <id>``
     - Cancel a queued job or send ``SIGTERM`` to a running job
   * - ``queue clear``
     - Remove completed/cancelled jobs (add ``--all`` to remove all non-running jobs)
   * - ``queue slurm``
     - Export queued jobs into a portable Slurm job-array ``.sbatch`` script

.. _pipeline_cli:

Pipeline (Config File)
----------------------

.. code-block:: bash

   paracell analyze [path_to_config] [--shard-idx 0 --num-shards 4]

.. list-table::
   :header-rows: 1
   :widths: 25 75
   :class: align-left

   * - Argument
     - Description
   * - ``path_to_config``
     - | Optional path to the analysis pipeline YAML config file.
       | Defaults to ``config.yaml`` inside the Paracell package directory.
       | See :ref:`config <analysis_pipeline_config>` for the schema.
   * - ``--shard-idx / --num-shards``
     - Optional 0-based shard index and shard count for deterministic multi-GPU execution.

This command executes illumination correction (if enabled), optional Virtual Cell Painting translation, instance segmentation, single-cell or FOV-level feature extraction, and streaming Parquet QC aggregation.

.. warning::

   If rerunning analysis after modifying the raw image files on disk, delete or recreate the analysis output folder first.

.. _append_vs_overwrite:

Resume, Append, and Overwrite Modes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``save_analysis_mode`` controls how existing per-FOV checkpoints are handled:

- **resume** (recommended): skips FOVs whose segmentation and requested feature columns are already present on disk, resuming cleanly after interruption or preemption.
- **append**: loads existing per-FOV outputs and computes only newly added analyses while keeping previously extracted feature prefixes.
- **overwrite**: recomputes segmentation/features for all FOVs and replaces existing outputs.

.. caution::

   ``plate.json`` stores absolute paths. If you move an output folder before resuming or appending, run :ref:`paracell regenerate plate_json <regenerate_cli>` first.

.. _virtual_stain_cli:

Virtual Cell Painting
---------------------

.. code-block:: bash

   paracell virtual-stain predict --input-dir ./bf_plate --output-dir ./virtual_cp
   paracell virtual-stain train --data-dir ./paired_cp_bf --output-dir ./checkpoints

Run ``paracell virtual-stain --help`` for tiling (``tiled_blend``, ``quadrant``, ``full``), Hugging Face weight loading (``nguyenldavid/paracell-virtual-cp``), and training flags.

Training, Evaluation, and Pseudolabelling
-----------------------------------------

.. code-block:: bash

   paracell train <path_to_seg_config>
   paracell eval <path_to_seg_config>
   paracell pseudolabel <path_to_pseudolabel_config>

- ``train`` fine-tunes a 3-channel Cellpose segmentation model (see :ref:`training_script_config`).
- ``eval`` evaluates a trained Cellpose model against ground-truth masks.
- ``pseudolabel`` extracts pseudolabelling features with ``cyto3``, filters GFP-positive cells, and writes ``train``, ``test``, and ``holdout`` splits (see :ref:`pseudolabelling_config`).

Clearing Temp Files
-------------------

.. code-block:: bash

   paracell clear <path_to_config> [illumcor] [seg] [outputs]

Deletes selected intermediate artifacts (illumination correction models, segmentation masks, or per-FOV outputs) from the configured output directory.

.. _regenerate_cli:

Regenerate
----------

Regenerate Plate JSON
^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   paracell regenerate plate_json [--force] <parent_dir> <plate_type>

Rebuilds ``plate.json`` from the output files in ``parent_dir`` (``plate_type``: ``chao_lab``, ``cell_painting``, ``generic``, or ``auto``). Use this after moving an output folder so paths remain valid for ``resume`` / ``append`` runs.

Rename Plate
^^^^^^^^^^^^

.. code-block:: bash

   paracell regenerate rename_plate [--force] <parent_dir> <plate_type> <new_plate_name>

Updates ``METADATA__Name`` in ``plate.json``. For ``cell_painting`` plates, also renames per-FOV files (``*_seg.npy/.npz``, ``*_cells.csv``, ``*_imdata.json``) and refreshes ``METADATA__Prefix`` / ``METADATA__FOV_Prefix``.

Regenerate Imdata
^^^^^^^^^^^^^^^^^

.. code-block:: bash

   paracell regenerate imdata [--force] <parent_dir>

Rewrites per-FOV ``_imdata.json`` files from ``plate.json``. Run ``paracell regenerate plate_json`` first if ``plate.json`` is missing or out of date.
