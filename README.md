# Paracell
Paracell is a cell analysis pipeline that segments, extracts features and analyzes cells from raw microscopy data.

## Modules
Below are the command line modules of Paracell.

### Analysis Pipeline
The analysis pipeline segments and extracts features for all images in a plate.

Plates are analyzed in two formats. The chao lab format and the cell painting format.\
There is currently limited support for the cell painting format.

#### Chao Lab Format
The raw microscopy data is a single directory containing all the images from a plate. The images should be tif files named named `<well>--W<well number>--P<position number>--Z00002--T00000<separator>_<channel>.tif` eg `A1--W00001--P00002--Z00002--T00000--3D Decon_Cy3.tif`.
- `<well>` is a letter and number eg `A1`.
- `<well number>` is the well number in the plate.
- `<position number>` is the position of the image in the well. This is a single FOV.
- `<separator>` is usually `--3D Decon` for the data.
- `<channel>` is the channel being imaged. For this data set, it's generally DAPI, Cyan, FITC, Cy3 and Cy5.

#### Cell Painting Format
The raw microscopy directory should be the project specific nesting folder. Please see the [cell painting documentation](https://broadinstitute.github.io/cellpainting-gallery/data_structure.html) for more information.\
Due to limited support, it's expected that there is a workspace folder with analysis folders containing at least `Image.csv` for each well. This is used for determining which image files correspond to which channel.

#### Output Format
```
<output folder>
├── illumcor
│   └── illumcor images
├── plate.json
├── analysis files
```
Illumcor images are tif files corresponding to each channel. These are illumination corrected images.\
Plate.json contains the plate information for the plate being analyzed.\
Analysis files:
- `<fov prefix>_imdata.json` contains FOV metadata.
- `<fov prefix>_seg.npy` cellpose segmentation file for the FOV. Contains masks, outlines and other properties. This can be either `_seg.npy` or `_seg.npz` depending if compression is enabled.
- `<fov prefix>_cells.csv` contains the cells of the FOV with corresponding analysis properties. This doesn't exist if `quality_control` is enabled as that aggregates all cells into a parquet.
- `all_cells.parquet` contains all cells with corresponding analysis properties. Created only when `quality_control` is enabled.
- `plate_cells.parquet` average statistics for each cell per well. Created only when `quality_control` is enabled.

#### Config Format
The configuration files are *yaml* files. See the [config file](./config.yaml) for an example. The possible fields are:
- `plate_name`: The name of the plate. Can be anything for chao lab format, but must be the name of the plate inside the cell painting directory.
- `plate_type`: `chao_lab` or `cell_painting`.
- `image_dir`: The directory containing the raw microscopy images.
- `output_dir`: The directory to save the analysis results.
- `channels`: A list of channels to analyze.
- `is_new_plate`: Whether the plate is a new plate. Recommended to set to true.
- `quality_control`: Whether to run quality control. This aggregates all the cell csvs into a single parquet.
- `well_range`: [start_well, end_well] to analyze. Uses python slice notation, and end_well is not included. Recommended to set to `[null, null]` to analyze all wells from first to last.
- `n_workers`: The number of workers to use for analysis.
- `illumination_correction_config`:
    - `use_illumcor`: Whether to use illumination correction. Use if images aren't illumination corrected.
    - `illumcor_model_path`: Recommended to use default.
    - `illumcor_path`: Recommended to use default.
- `segmentation_config`:
    - `channels`: Channels used by the cellpose segmentor, as expected in that order. Most models are nuclear, cytoplasm, GFP. GFP is optional.
    - `seg_model_path`: Path to the segmentation model, or none to use cyto3. There can only be two channels when using cyto3.
    - `seg_override`: If previously created seg files are to be overridden.
    - `save_compressed`: Whether to save the segmentation in a compressed format.
    - `batch_size`: The batch size to use for segmentation.
    - `load_workers`: The number of workers to use for loading images.
    - `image_cell_diam`: The diameter of cells per image in pixels. Used by the cellpose model.
- `analyses`: List of analyses to run. List of possible analyses are:
    - `Texture Analysis`: Texture analysis of the cells.
    - `Colocalization Analysis`: Colocalization analysis of the cells.
    - `Basic Shape Analysis`: Basic shape analysis of the cells.
    - `Intensity Analysis`: Analyzes intensity of channels of the cells.
    - `Object Analysis`: Object analysis of the cells.
    - `Compartment Analysis`: Compartment analysis of the cells.
    - `DINOv2`: DINOv2 deep feature analysis of the cells.
    - `RGBDINOv2`: Deep feature using the coloured FOV images.

#### Running the Analysis Pipeline
Run the main file inside the `paracell/paracell` directory.\
To run analysis `python main.py run <config file>`.

### Training Segmentation Model
Please refer to [segmentation training](./paracell/segmentation/README.md).
### Pseudolabelling
This will be added in the future.

## Paracell As A Python Library
Docs will be added in the future.

## Installation
1. Ensure python and conda-build are installed in the conda environment.
2. Install xformers, torch and torchvision.
3. Use pip to install the following:
    ```
    pip install numpy opencv-python torch scikit-learn scikit-image typer omegaconf pandas matplotlib BaSiCPy tensorboard segmentation-models-pytorch mahotas pycocotools plotly harmonypy pytest seaborn pyarrow fastparquet xgboost umap-learn natsort numba scipy roifile fastremap psutil
    ```
4. Add paracell to the conda environment.
    ```
    conda develop <path to paracell>
    conda develop <path to paracell>/paracell
    ```
    Note path to paracell is the root of this directory.
