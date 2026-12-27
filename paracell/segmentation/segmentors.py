import atexit
import json
import os
import subprocess
import tempfile
from abc import ABC, abstractmethod
from typing import Any, Dict, Generic, List, Optional, TypeVar, Union

import numpy as np
import torch

try:
    from cellpose import models, utils
except ImportError:
    models = None  # type: ignore[assignment]
    utils = None  # type: ignore[assignment]
import paracell.improcess.manipulation as manip
from paracell.paradata import FOV
from paracell.paralog import get_paralogger
from paracell.segmentation.utils import cellpose_flows_to_save_flows, get_cell_probabilities
from paracell.utils.io import atomic_save_seg, load_seg


class SegmentationOutput:
    """Base class for anything related to the segmentation of FOVs."""

    def __init__(self, masks: np.ndarray, outlines: np.ndarray):
        self.masks = masks
        self.outlines = outlines
        self.outlines_list = None

    def add_outlines_list(self) -> List[np.ndarray]:
        self.outlines_list = utils.outlines_list(self.masks)

        return self.outlines_list


class CellposeSegmentationOutput(SegmentationOutput):
    """Segmentation output for Cellpose."""

    def __init__(
        self,
        masks: np.ndarray,
        outlines: np.ndarray,
        flows: np.ndarray,
        mask_probabilities: Optional[np.ndarray] = None,
    ):
        super().__init__(masks, outlines)
        self.flows = flows
        self.mask_probabilities = mask_probabilities


SegmentationOutputGeneric = TypeVar("SegmentationOutputGeneric", bound=SegmentationOutput)


class Segmentor(ABC, Generic[SegmentationOutputGeneric]):
    """Base class for anything relted to the segmentation of FOVs."""

    def __init__(self, save_compressed: bool = True):
        self._seg_dir = None
        self.save_compressed = save_compressed

    @abstractmethod
    def segment_fov(
        self,
        fov: FOV,
        include_outlines_list: Optional[bool] = False,
        update_fov: Optional[bool] = True,
    ) -> SegmentationOutputGeneric:
        """Segment a FOV.

        Args:
            fov (FOV): FOV to segment.
            include_outlines_list (bool, optional): Whether or not to compute outlines list.\
                Takes additional computational power. Defaults to False.
            update_fov (bool, optional): Whether or not to update the FOV's masks and outlines.\
                Defaults to True.
        Returns:
            SegmentationOutput: Masks, outlines and other data of the FOV.
        """
        pass

    def set_seg_dir(self, seg_dir: Union[str, None]):
        """Set the directory for the segmentation outputs.
        Note: this will be overwritten by the FOV's parent directory if that is set.

        Args:
            seg_dir (str | None): Directory for the segmentation outputs. If None, this unsets it.
        """
        self._seg_dir = seg_dir

    def get_seg_path(self, fov: FOV, update_fov: bool = False) -> str:
        """Gets path segemetations are saved to for an FOV.

        The path is the first path that exists (in the following order):
        1. FOV's seg_path
        2. Segmentor's seg dir
        3. Plate's output_dir (if FOV has a parent plate)
        4. FOV's parent dir

        The dirs have the FOV prefix and _seg.npy appended.

        Args:
            fov (FOV): FOV to get the segmentation path for.
            update_fov (bool, optional): Whether or not to update the\
                FOV's seg_path with the calculated path.\
                Defaults to False.
        Returns:
            str: Path to segmentation file.
        Raises:
            ValueError: If all places where the seg path could be set are not set.
        """
        if fov.seg_path is not None:
            return fov.seg_path

        # 2. Segmentor's seg dir
        seg_dir = self._seg_dir

        # It's ok for empty strings to be considered None
        if not seg_dir:
            # 3. If FOV has a parent plate, use its output_dir
            if fov.get_parent() is not None and fov.get_parent().get_parent() is not None:
                seg_dir = fov.get_parent().get_parent().output_dir
            else:
                seg_dir = fov.parent_path

        if not seg_dir:
            raise ValueError("No segmentation directory set.")

        ext = ".npz" if self.save_compressed else ".npy"
        seg_path = os.path.join(seg_dir, f"{fov.prefix}_seg{ext}")
        if update_fov:
            fov.set_seg_path(seg_path)

        return seg_path


class CellposeLoadSegmentor(Segmentor[CellposeSegmentationOutput]):
    """Pseudosegmentor that loads presegmented cellpose masks from file."""

    def __init__(self, save_compressed: bool = True):
        super().__init__(save_compressed)

    def segment_fov(
        self,
        fov: FOV,
        include_outlines_list: Optional[bool] = False,
        update_fov: Optional[bool] = True,
    ) -> CellposeSegmentationOutput:
        seg_path = self.get_seg_path(fov)

        # Try loading loading the other format(npz vs npz).
        if not os.path.exists(seg_path):
            if seg_path.endswith("npz"):
                suffix, other_suffix = ["npz", "npy"]
            else:
                suffix, other_suffix = [seg_path[-3:], "npz"]

            seg_path = seg_path[:-3] + other_suffix
            if os.path.exists(seg_path):
                get_paralogger().warning(
                    "Loaded %s instead of %s. Double check segmentor compression settings!",
                    other_suffix,
                    suffix,
                )
            else:
                raise ValueError(f"Seg file {seg_path} not found when using load segmentor.")

        dat = load_seg(seg_path)

        masks = dat["masks"]
        outlines = dat["outlines"]
        flows = dat["flows"]
        mask_probabilities = dat.get("mask_probabilities", None)

        output = CellposeSegmentationOutput(masks, outlines, flows, mask_probabilities)

        if include_outlines_list:
            output.add_outlines_list()

        if update_fov:
            fov.set_masks(masks)
            fov.set_outlines(outlines)

        return output


class FOVSegmentor(Segmentor[SegmentationOutputGeneric], ABC):
    """Segmentor used for segmenting FOVs into masks and outlines."""

    def __init__(self, save_compressed: bool = True):
        super().__init__(save_compressed)
        self._model = self.create_model()
        self._seg_chans = []

    @abstractmethod
    def create_model(self):
        """Create the inner default model for segmentation."""
        pass

    def initialize(self):
        """Loads the model with the default parameters."""
        self._model = self.create_model()

    def deallocate(self):
        """Deallocate the inner model."""
        self._model = None

    def is_loaded(self) -> bool:
        """Check if the inner model is loaded."""
        return self._model is not None

    def get_seg_input(self, fov: FOV) -> np.ndarray:
        """Get segmentation input, stacked channels in order, for FOV.

        Missing channels will be zeros with the shape of the other
        channels of the FOV.

        Args:
            fov (FOV): FOV to generate the stacked image of.

        Raises:
            ValueError: when the FOV has no channels.

        Returns:
            np.ndarray: stacked image
        """
        if not fov.is_channels_loaded():
            raise ValueError("No channels present on FOV when creating seg input.")

        # Get the H, W of the FOV channels for filling in
        # missing channels.
        sample_channel = [chan for chan in fov.channels.values() if chan is not None][0]
        height, width = sample_channel.shape[-2:]
        ordered_chans = []

        for channel in self._seg_chans:
            if channel not in fov.channels.keys() or fov.get_channel(channel) is None:
                chan = np.zeros((height, width), dtype=np.uint16)
            else:
                chan = fov.get_channel(channel)

            ordered_chans.append(chan)

        return np.dstack(ordered_chans)

    @abstractmethod
    def segment_images(self, images: List[np.ndarray]) -> List[SegmentationOutputGeneric]:
        """Segment a list of images."""
        pass

    @abstractmethod
    def save_seg_output(self, seg_output: SegmentationOutputGeneric, save_path: str):
        """Save segmentation output to file."""
        pass

    def segment_fov(
        self,
        fov: FOV,
        include_outlines_list: Optional[bool] = False,
        update_fov: Optional[bool] = True,
    ) -> SegmentationOutputGeneric:
        return self.bulk_segment_fovs(
            fovs=[fov], update_fovs=update_fov, include_outlines_list=include_outlines_list
        )[0]

    def bulk_segment_fovs(
        self,
        fovs: List[FOV],
        update_fovs: Optional[bool] = True,
        include_outlines_list: Optional[bool] = False,
    ) -> List[SegmentationOutputGeneric]:
        """Segment FOVs in bulk, typically in list of batch sizes.

        This method loads required FOV channels, if not already loaded.

        Args:
            fovs (List[FOV]): List of FOVs to segment.
            update_fovs (bool, optional): Whether or not to update the FOVs' masks and outlines.\
                Defaults to True.
            include_outlines_list (bool, optional): Whether or not to compute outlines list.\
                Defaults to False.
        Returns:
            List[SegmentationOutputGeneric]: List of segmentation outputs.
        """
        seg_inputs = []
        for fov in fovs:
            # Ensure FOV channels are loaded.
            if not fov.is_channels_loaded():
                fov.load_channels(suffixes=self._seg_chans)

            seg_inputs.append(self.get_seg_input(fov))
        seg_outputs = self.segment_images(seg_inputs)

        # Add the outlines list to the seg_outputs and
        # update the fovs if needed
        for seg_output, fov in zip(seg_outputs, fovs):
            if update_fovs:
                fov.set_masks(seg_output.masks)
                fov.set_outlines(seg_output.outlines)

            if include_outlines_list:
                seg_output.add_outlines_list()

        return seg_outputs

    def bulk_segment_and_save_fovs(
        self, fovs: List[FOV], update_fovs: bool = True, include_outlines_list: bool = False
    ) -> List[SegmentationOutputGeneric]:
        """Bulk segments FOVs and saves the segmentation outputs to files."""
        seg_outputs = self.bulk_segment_fovs(fovs, update_fovs, include_outlines_list)
        for seg_output, fov in zip(seg_outputs, fovs):
            self.save_seg_output(seg_output, self.get_seg_path(fov))

        return seg_outputs


class DefaultCellposeSegmentor(FOVSegmentor[CellposeSegmentationOutput]):
    def __init__(
        self,
        params: dict = {},
        seg_chan1: str = "Cyan",
        seg_chan2: str = "DAPI",
        image_diam: int = 30,
        output_path: str = "",
        save_flows: bool = False,
        save_compressed: bool = True,
    ):
        super().__init__(save_compressed)
        self.params = params
        self._seg_chans = [seg_chan1, seg_chan2]
        self.set_seg_dir(output_path)

        self.save_flows = save_flows

        # Diameter of cells in FOV used for segmentation.
        # This is NOT the diameter for the model!
        self.per_image_diam = image_diam

        # These parameters are to support the 2ch images.
        self._channel_axis = None
        self._channels = [1, 2]

    def _get_device_and_gpu(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return {"gpu": device == "cuda", "device": torch.device(device)}

    def create_model(self):
        return models.CellposeModel(model_type="cyto3", **self._get_device_and_gpu())

    def save_seg_output(self, seg_output: CellposeSegmentationOutput, save_path: str):
        """Save segmentation output to file."""
        # These flows are in the model eval flow format.
        # Typically cellpose saves them in the save format.
        # Save format: https://cellpose.readthedocs.io/en/latest/outputs.html
        flows = seg_output.flows
        if self.save_flows:
            Ly, Lx = seg_output.masks.shape[-2:]
            flows = cellpose_flows_to_save_flows(flows, Ly, Lx)
        else:
            # Cellpose gui sometimes saves flows like this.
            # But they may also save it as [[], [], [], [], [[]]]
            # Based on the docs the last two arrays are used internally.
            flows = [[], [], []]

        dat = {
            "outlines": seg_output.outlines,
            "masks": seg_output.masks,
            "mask_probabilities": seg_output.mask_probabilities,
            # This is for cellpose gui. Generally the pseudolabelled image
            # have green/blue as the cyto and nuc channels.
            "chan_choose": [2, 3],
            "ismanual": np.zeros(seg_output.masks.max(), bool),
            "filename": save_path,
            "flows": flows,
            "diameter": None,
        }

        if self.save_compressed and save_path.endswith(".npy"):
            raise ValueError("Use .npz to save when compression is turned on.")
        elif not self.save_compressed and save_path.endswith(".npz"):
            raise ValueError("Use .npy to save when compression is turned off.")

        atomic_save_seg(save_path, dat, compressed=self.save_compressed)

    def segment_images(self, images: List[np.ndarray]) -> List[CellposeSegmentationOutput]:
        masks, flows, styles = self._model.eval(
            images,
            channels=self._channels,
            diameter=self.per_image_diam,
            batch_size=8,
            channel_axis=self._channel_axis,
            normalize=True,
            **self.params,
        )

        seg_outputs = []

        for mask, flow in zip(masks, flows):
            outlines = manip.masks_to_outlines(mask)
            cell_prob = get_cell_probabilities(mask, flow[2])
            seg_outputs.append(CellposeSegmentationOutput(mask, outlines, flow, cell_prob))

        return seg_outputs


class ThreeChannelCellposeSegmentor(DefaultCellposeSegmentor):
    def __init__(
        self,
        model_path: str,
        seg_chan1: str = "DAPI",
        seg_chan2: str = "Cyan",
        seg_chan3: str = "FITC",
        image_diam: int = 100,
        output_path: str = "",
        save_flows: bool = False,
        save_compressed: bool = True,
        channel_axis: int = -1,
    ):
        self._model_path = model_path
        super().__init__(
            params={
                "flow_threshold": 0.7,
                "cellprob_threshold": -3,
            },
            seg_chan1=seg_chan1,
            seg_chan2=seg_chan2,
            image_diam=image_diam,
            output_path=output_path,
            save_flows=save_flows,
            save_compressed=save_compressed,
        )

        # Add the 3rd channel
        self._seg_chans.append(seg_chan3)

        # Overrite properties for 3ch.
        self._channels = None
        self._channel_axis = channel_axis

    def create_model(self):
        # diam_mean isn't specified since it'll be overwritten
        # by the value from the loaded model.
        return models.CellposeModel(
            pretrained_model=self._model_path, nchan=3, **self._get_device_and_gpu()
        )


def _installed_cellpose_major() -> Optional[int]:
    """Major version of the cellpose installed in this environment (None if unknown)."""
    try:
        from importlib.metadata import version

        return int(version("cellpose").split(".")[0])
    except Exception:
        return None


class _CPSAMBridge:
    """Client for the persistent ``_cpsam_worker.py`` subprocess (JSON lines over stdin/stdout,
    image/mask payloads exchanged via ``.npz`` files in a temp dir that respects ``TMPDIR``)."""

    def __init__(
        self,
        python: str,
        worker_script: str,
        gpu: bool,
        batch_size: int,
        eval_params: Dict[str, Any],
        pretrained: str = "cpsam",
    ):
        cmd = [
            python,
            worker_script,
            "--pretrained",
            pretrained,
            "--gpu",
            str(int(gpu)),
            "--batch-size",
            str(batch_size),
            "--eval-params",
            json.dumps(eval_params),
        ]
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        # stderr is inherited so model-load logs / tracebacks are visible and can never fill a pipe.
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env
        )
        self._tmp_root = tempfile.mkdtemp(prefix="cpsam_", dir=os.environ.get("TMPDIR") or None)
        atexit.register(self.close)
        ready = self._read_msg()
        if not ready.get("ready"):
            self.close()
            raise RuntimeError(
                f"Cellpose-SAM worker failed to start: {ready.get('error')}\n"
                f"{ready.get('traceback', '')}"
            )
        self.cellpose_version = ready.get("cellpose_version")

    def _read_msg(self) -> dict:
        line = self._proc.stdout.readline()
        if not line:
            code = self._proc.wait()
            raise RuntimeError(
                f"Cellpose-SAM worker exited unexpectedly (code {code}); see stderr."
            )
        return json.loads(line)

    def segment(self, images: List[np.ndarray]):
        """Returns ``(masks, cellprobs)`` lists, one entry per input image."""
        if self._proc.poll() is not None:
            raise RuntimeError(
                f"Cellpose-SAM worker is not running (code {self._proc.returncode})."
            )
        in_path = os.path.join(self._tmp_root, "in.npz")
        out_path = os.path.join(self._tmp_root, "out.npz")
        try:
            np.savez(in_path, **{f"img_{i}": im for i, im in enumerate(images)})
            req = {"cmd": "segment", "input": in_path, "output": out_path, "n": len(images)}
            self._proc.stdin.write(json.dumps(req) + "\n")
            self._proc.stdin.flush()
            resp = self._read_msg()
            if not resp.get("ok"):
                raise RuntimeError(
                    f"Cellpose-SAM worker error: {resp.get('error')}\n{resp.get('traceback', '')}"
                )
            with np.load(out_path) as npz:
                masks = [npz[f"mask_{i}"] for i in range(len(images))]
                cellprobs = [npz[f"cellprob_{i}"] for i in range(len(images))]
            return masks, cellprobs
        finally:
            for pth in (in_path, out_path):
                if os.path.exists(pth):
                    os.remove(pth)

    def close(self):
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
        if proc is not None:
            for stream in (proc.stdin, proc.stdout):
                try:
                    stream.close()
                except Exception:
                    pass
        root = getattr(self, "_tmp_root", None)
        if root and os.path.isdir(root):
            import shutil

            shutil.rmtree(root, ignore_errors=True)
        try:
            atexit.unregister(self.close)
        except Exception:
            pass


class CellposeSAMSegmentor(FOVSegmentor[CellposeSegmentationOutput]):
    """Cellpose-SAM (``cpsam``, Cellpose v4) segmentor.

    Cellpose v4 dropped the ``channels=`` argument of ``eval()``; it takes 1-3 channel HWC images
    directly and needs no diameter, so ``image_cell_diam`` from the config is deliberately unused.

    Two execution modes:

    * **native** (``external_python=None``): requires ``cellpose>=4`` in the current environment.
    * **bridge** (``external_python="/path/to/cellpose-sam/bin/python"``): a persistent worker
      (``_cpsam_worker.py``) runs in a separate environment, so Cellpose v4 can coexist with the
      main environment's ``cellpose==3.1.1.1`` + custom 3-channel model. ``save_flows`` is not
      supported in this mode (only the cell-probability map is returned).

    Args:
        channels: Up to three channel names fed to the model, in order (extras are ignored).
        params: Extra ``CellposeModel.eval`` kwargs (e.g. ``flow_threshold``, ``cellprob_threshold``).
        external_python: Interpreter of the isolated Cellpose v4 environment (enables bridge mode).
        worker_script: Override the worker script path (testing).
    """

    def __init__(
        self,
        channels: Optional[List[str]] = None,
        params: Optional[dict] = None,
        output_path: str = "",
        save_flows: bool = False,
        save_compressed: bool = True,
        batch_size: int = 8,
        external_python: Optional[str] = None,
        worker_script: Optional[str] = None,
        pretrained_model: str = "cpsam",
    ):
        # Attributes needed by create_model() must exist before FOVSegmentor.__init__ runs it.
        self.params = dict(params or {})
        self.batch_size = int(batch_size)
        self.external_python = external_python or None
        self.pretrained_model = pretrained_model
        self.worker_script = worker_script or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "_cpsam_worker.py"
        )
        self.save_flows = save_flows
        if self.save_flows and self.external_python:
            raise ValueError("save_flows is not supported by the Cellpose-SAM subprocess bridge.")
        super().__init__(save_compressed)
        self._seg_chans = list(channels if channels else ["DAPI", "Cyan", "FITC"])[:3]
        self.set_seg_dir(output_path)

    # Same on-disk format as the other Cellpose segmentors.
    save_seg_output = DefaultCellposeSegmentor.save_seg_output

    @staticmethod
    def _use_gpu() -> bool:
        return torch.cuda.is_available()

    def create_model(self):
        use_gpu = self._use_gpu()
        # Use tile batch size 32 on >=12 GB CUDA GPUs (self.batch_size is often the FOV batch size 6-8)
        tile_bs = self.batch_size
        if use_gpu:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            try:
                vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
                if vram_gb >= 11.0:
                    tile_bs = max(tile_bs, 32)
            except Exception:
                pass
        self._tile_batch_size = tile_bs

        if self.external_python:
            return _CPSAMBridge(
                self.external_python,
                self.worker_script,
                use_gpu,
                tile_bs,
                self.params,
                self.pretrained_model,
            )
        major = _installed_cellpose_major()
        if major is not None and major < 4:
            raise RuntimeError(
                f"CellposeSAMSegmentor needs cellpose>=4 but cellpose {major}.x is installed. "
                "Install cellpose>=4 in a separate environment and set `external_python` to its interpreter."
            )
        model = models.CellposeModel(pretrained_model=self.pretrained_model, gpu=use_gpu)
        if (
            use_gpu
            and os.environ.get("PARACELL_TORCH_COMPILE", "1") != "0"
            and hasattr(torch, "compile")
        ):
            try:
                if torch.cuda.get_device_capability(0)[0] >= 8 and hasattr(model, "net"):
                    model.net = torch.compile(model.net, mode="default")
                    get_paralogger().info(
                        "Compiled Cellpose-SAM net with torch.compile(mode='default') (tile_bs=%d)",
                        tile_bs,
                    )
            except Exception as exc:
                get_paralogger().warning(
                    "torch.compile failed for Cellpose-SAM (%s); falling back to eager", exc
                )
        return model

    def deallocate(self):
        if isinstance(self._model, _CPSAMBridge):
            self._model.close()
        super().deallocate()

    def segment_images(self, images: List[np.ndarray]) -> List[CellposeSegmentationOutput]:
        # Cellpose v4 accepts (H, W) or (H, W, C<=3); squeeze degenerate channel axes.
        images = [im[..., 0] if im.ndim == 3 and im.shape[-1] == 1 else im for im in images]

        if isinstance(self._model, _CPSAMBridge):
            masks, cellprobs = self._model.segment(images)
            flows = [[None, None, cp] for cp in cellprobs]
        else:
            eval_bs = getattr(self, "_tile_batch_size", self.batch_size)
            masks, flows, _styles = self._model.eval(images, batch_size=eval_bs, **self.params)
            if isinstance(masks, np.ndarray) and len(images) == 1 and masks.ndim == 2:
                masks, flows = [masks], [flows]

        seg_outputs = []
        for mask, flow in zip(masks, flows):
            mask = np.asarray(mask)
            outlines = manip.masks_to_outlines(mask)
            cell_prob = get_cell_probabilities(mask, flow[2])
            seg_outputs.append(CellposeSegmentationOutput(mask, outlines, flow, cell_prob))
        return seg_outputs
