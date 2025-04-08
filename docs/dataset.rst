Dataset Format
==============

Training Dataset
----------------
To be added.

Seg Files
^^^^^^^^^
Files ending in ``_seg.npy`` or ``_seg.npz`` are seg files. These store the segmentation data, such as masks. This is a modified version of `cellpose's format <https://cellpose.readthedocs.io/en/latest/outputs.html#seg-npy-output>`_.

- The npy files are compatible with `cellpose's seg files <https://cellpose.readthedocs.io/en/latest/outputs.html#seg-npy-output>`_.
- The npz are compressed versions of npy files. Generally masks compress well, but flows do not.

Depending on the pipeline being run, paracell may add a few additional properties to the cellpose seg format:

- ``mask_probabilities`` 
- ``cl_computed_flows``
- ``cyan_threshold``