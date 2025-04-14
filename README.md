# Paracell
Paracell is a cell analysis pipeline that segments, extracts features and analyzes cells from raw microscopy data.

## Documentation
This README gives a brief rundown of Paracell and how to use it. Read the detailed documentation for specific details about what everything does. The documentation can be compiled using the [compile instructions](#compiling-documentation).

## Modules
Below are the command line modules of Paracell. For more specific details, please refer to the documentation.

### Analysis Pipeline
The analysis pipeline segments and extracts features for all images in a plate.

Plates are analyzed in two formats. The chao lab format and the cell painting format.\
There is currently limited support for the cell painting format.

To run analysis `paracell analyze <config file>`.

### Training Segmentation Model
Please refer to [segmentation training](./paracell/segmentation/README.md).

### Pseudolabelling
This will be added in the future.

## Installation
1. Ensure python is installed in the conda environment.
2. Optionally, install xformers, torch and torchvision.
3. Clone the Paracell repository.
    ```
    git clone https://github.com/chaolabcanada/paracell.git
    ```
4. Navigate into the Paracell folder and install Paracell as an experimental pip package.
    ```
    pip install -e .[dev]
    ```

## Compiling Documentation

The documentation for Paracell is written using Sphinx. Navigate into the `docs` folder and run `make html`.

Then the documentation can be previewed by opening `docs/_build/index.html` with the browser.
