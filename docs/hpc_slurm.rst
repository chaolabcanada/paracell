Multi-GPU and Slurm Sharding
============================

Paracell scales across multiple GPUs and Slurm nodes by partitioning fields of view deterministically using ``fov_index % num_shards``. Each shard writes isolated Parquet outputs and metadata with no cross-process locks, then merges into standard plate outputs once all shards finish.

CLI Usage
---------

Pass ``--shard-idx`` and ``--num-shards`` to ``paracell analyze``:

.. code-block:: bash

   CUDA_VISIBLE_DEVICES=0 paracell analyze config.yaml --shard-idx 0 --num-shards 4 &
   CUDA_VISIBLE_DEVICES=1 paracell analyze config.yaml --shard-idx 1 --num-shards 4 &
   CUDA_VISIBLE_DEVICES=2 paracell analyze config.yaml --shard-idx 2 --num-shards 4 &
   CUDA_VISIBLE_DEVICES=3 paracell analyze config.yaml --shard-idx 3 --num-shards 4 &
   wait

Each shard writes:

- ``shard_<i>_of_<n>_all_cells.parquet``
- ``shard_<i>_of_<n>_plate_cells.parquet``
- ``shard_<i>_of_<n>_plate.json``

Slurm Array Template
--------------------

A portable Slurm template is provided at ``slurm/paracell_gpu_array.sbatch``. It stages raw images to node-local scratch, pins BLAS/OpenMP threads to avoid oversubscription across CPU workers, launches one shard per GPU, and copies outputs back to shared storage.

Single node (4 GPUs):

.. code-block:: bash

   PARACELL_CONFIG=config.yaml \
   IMAGE_SRC=/path/to/raw/images \
   RESULT_DIR=/path/to/outputs \
     sbatch --account=<YOUR_SLURM_ACCOUNT> slurm/paracell_gpu_array.sbatch

Multi-node array (e.g., 4 nodes x 4 GPUs = 16 shards):

.. code-block:: bash

   ARRAY_SIZE=4 \
   PARACELL_CONFIG=config.yaml \
   IMAGE_SRC=/path/to/raw/images \
   RESULT_DIR=/path/to/outputs \
     sbatch --account=<YOUR_SLURM_ACCOUNT> --array=0-3 slurm/paracell_gpu_array.sbatch

Merging Completed Shards
------------------------

After all shards finish, run ``slurm/merge_shards.py`` to validate shard completeness, schema consistency, and non-overlapping FOV prefixes before producing the unified plate tables:

.. code-block:: bash

   python slurm/merge_shards.py \
     --shard-dir /path/to/outputs \
     --out-dir /path/to/outputs/merged \
     --num-shards 4
