Command Line Interface
======================

After installing, Paracell can be run directly through the terminal with the ``paracell`` command. This runs the ``cli.py`` file in the Paracell module.

Paracell will list its commands when running ``paracell`` or the help command (``paracell --help``).

Run ``paracell --help <command>`` to get more information on a command.

.. note::

   Inside the commands, arguments in square brackets are optional and arguments inside angle brackets are required.

.. _pipeline_cli:

Pipeline
--------
.. code-block:: bash

   paracell analyze [path_to_config]

.. list-table::
   :header-rows: 1
   :widths: 25 75
   :class: align-left

   * - **Argument**
     - **Description**
   * - ``path_to_config``
     - | Optional path to the feature extraction/analysis yaml config file.
       | Defaults to the ``config.yaml`` inside Paracell's code directory.
       | See :ref:`config <analysis_pipeline_config>` for the format.

**Description**:

   This command does illumination correction, segmentation, and feature extraction.

   1. It begins by illumination correcting all images, if enabled.
   2. It performs segmentation, with specified Cellpose model and channels.
   3. Runs specified analyses on every segmented cell.

.. warning::

   If rerunning analysis after modifying the files inside the raw image directory, it's recommended to delete the analysis output folder first.

Training
--------
.. code-block:: bash

   paracell train <path_to_config>

.. list-table::
   :header-rows: 1
   :widths: 25 75
   :class: align-left

   * - **Argument**
     - **Description**
   * - ``path_to_config``
     - | Path to the training yaml config.
       | This is a **different** from the analysis pipeline config.
       | See :ref:`config <training_script_config>` for format.

**Description**:

   This command trains a three channel Cellpose model with the Paracell training loop.

Pseudolabelling
---------------
.. code-block:: bash

   paracell pseudolabel <path_to_config>

.. list-table::
   :header-rows: 1
   :widths: 25 75
   :class: align-left

   * - **Argument**
     - **Description**
   * - ``path_to_config``
     - | Path to the pseudolabelling yaml config.
       | This is **different** from the other configs.
       | See :ref:`config <pseudolabelling_config>` for format.

**Description**:

   This command creates training data for the training loop.
   1. Paracell analysis is run, using a custom analysis mixin for extracting pseudolabel related features.
   2. The images are filtered for only GFP cells, using these features and the threshold specified in the config.
   3. After filtering, this becomes the training seg data. The training data, along with stacked coloured images, are moved into the train, test, and holdout folder.

Clearing Temp Files
-------------------

.. code-block:: bash

   paracell clear-analysis-intermediates <path_to_config> [illumcor] [seg] [outputs]

.. list-table::
   :header-rows: 1
   :widths: 25 75
   :class: align-left

   * - **Argument**
     - **Description**
   * - ``path_to_config``
     - | Path to the analysis pipeline yaml config.
       | See :ref:`config <analysis_pipeline_config>` for format.
   * - ``illumcor``
     - If the illumination correction files should be deleted (``true`` or ``false``).
   * - ``seg``
     - If the segmentation files should be deleted (``true`` or ``false``).
   * - ``outputs``
     - If the cell analysis data (csvs) and the image data (json) files should be deleted (``true`` or ``false``).

**Description**:

   This command clears the analysis *folder* of intermediate files, depending on which you choose to delete.
