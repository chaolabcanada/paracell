# Paracell
Paracell is a cell analysis pipeline that segments, extracts features and analyzes cells from raw microscopy data.

## Modules
Below are the command line modules of Paracell.
### Analysis Pipeline
The analysis pipeline segments and extracts features for all images in a plate.

Plates are analyzed in two formats. The chao lab format and the cell painting format.\
There is currently limited support for the cell painting format.\

#### Chao Lab Format
The raw microscopy data is a single directory containing all the images from a plate. The images should be tif files named named `<well>--W<well number>--P<position number>--Z00002--T00000<separator>_<channel>.tif` eg `A1--W00001--P00002--Z00002--T00000--3D Decon_Cy3.tif`.
- `<well>` is a letter and number eg `A1`.
- `<well number>` is the well number in the plate.
- `<position number>` is the position of the image in the well. This is a single FOV.
- `<separator>` is usually `--3D Decon` for the data.
- `<channel>` is the channel being imaged. For this data set, it's generally DAPI, Cyan, FITC, Cy3 and Cy5.

#### Cell Painting Format
The raw miscroscopy directory should be the project specific nesting folder. Please see the [cell painting documentation](https://broadinstitute.github.io/cellpainting-gallery/data_structure.html) for more information.\
Due to limited support, it's expected that there is a workspace


### Training Segmentation Model
Please refer to [segmentation training](./paracell/segmentation/README.md).
### Pseudolabelling
This will be added in the future.

## Paracell As A Python Library

## Installation


