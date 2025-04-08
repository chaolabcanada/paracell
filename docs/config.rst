Config Structure
================

Analysis Pipeline
-----------------
Full Configuration Example
^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: yaml

   plate_name: plate_name
   plate_type: chao_lab
   image_dir: /path/to/raw/images
   output_dir: /path/to/save/analysis
   channels: [DAPI, Cyan, Cy3, Cy5, FITC]
   is_new_plate: true
   quality_control: true
   well_range: [0, null]
   n_workers: 8
   illumination_correction_config:
      use_illumcor: false
      illumcor_model_path: default
      illumcor_path: default
   segmentation_config:
      channels: [DAPI, Cyan]
      seg_model_path: null
      seg_override: false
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
      - DINOv2
      - RGBDINOv2

