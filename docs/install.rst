Installation
============

Prerequisites
-------------
Paracell can be installed using pip, so a Python (and preferably a Python environment), should be installed.

If you want xFormers to speed up deep feature extraction, with DINO, install xFormers first. See the `xFormers repo <https://github.com/facebookresearch/xformers#installing-xformers>`_. It's recommended to install a ``torch`` and ``torchvision`` alongside xFormers.

Main Installation
---------------------------
1. Clone the `Paracell GitHub repository <https://github.com/chaolabcanada/paracell>`_ into a folder.
2. In the terminal, navigate to the root of the Paracell directory.
3. Run ``pip install -e .`` to install Paracell as experimental. Optionally run ``pip install -e .[dev]`` to include all developer dependencies too. Dependencies should be installed automatically.

After installation:

- Paracell CLI can be run with the ``paracell`` command. More info: :doc:`Paracell CLI Guide <cli>`.
- Paracell can be imported as a Python package, ``import paracell``. More info: Paracell API Guide.
