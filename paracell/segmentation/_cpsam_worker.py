"""Persistent Cellpose-SAM (Cellpose v4) worker.

Runs inside an *isolated* Python environment that has ``cellpose>=4`` installed, so it can live
next to the main Paracell environment (``cellpose==3.1.1.1``) without dependency conflicts.
It depends only on numpy + cellpose + the standard library (it never imports ``paracell``).

Protocol (one JSON object per line; payload arrays travel through ``.npz`` files):

  worker -> parent  ``{"ready": true, "cellpose_version": "..."}``   once the model is loaded
  parent -> worker  ``{"cmd": "segment", "input": "<in.npz>", "output": "<out.npz>", "n": N}``
        in.npz  : ``img_0 .. img_{N-1}``      (H, W) or (H, W, C<=3) arrays
        out.npz : ``mask_i`` (int32 H x W), ``cellprob_i`` (float32 H x W) for each image
  worker -> parent  ``{"ok": true, "n": N}`` or ``{"ok": false, "error": "...", "traceback": "..."}``
  parent -> worker  ``{"cmd": "shutdown"}``  -> worker exits 0

stdout carries *only* protocol lines; anything the libraries print is redirected to stderr.
"""

import os
import sys

# Running ``python this_file.py`` puts this directory on sys.path, where sibling modules such as
# ``utils.py`` / ``config.py`` would shadow third-party imports. Drop it before importing anything.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import argparse  # noqa: E402
import json  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402


def _segment(model, req: dict, batch_size: int, eval_params: dict) -> dict:
    n = int(req["n"])
    with np.load(req["input"]) as npz:
        images = [npz[f"img_{i}"] for i in range(n)]

    masks, flows, _styles = model.eval(images, batch_size=batch_size, **eval_params)
    if isinstance(masks, np.ndarray) and n == 1 and masks.ndim == 2:
        masks, flows = [masks], [flows]

    out = {}
    for i in range(n):
        out[f"mask_{i}"] = np.asarray(masks[i]).astype(np.int32, copy=False)
        out[f"cellprob_{i}"] = np.asarray(flows[i][2]).astype(np.float32, copy=False)
    np.savez(req["output"], **out)
    return {"ok": True, "n": n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", default="cpsam")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-params", default="{}", help="JSON dict forwarded to CellposeModel.eval")
    args = ap.parse_args()

    # Keep the real stdout for protocol messages only.
    proto = sys.stdout
    sys.stdout = sys.stderr

    def send(obj: dict) -> None:
        proto.write(json.dumps(obj) + "\n")
        proto.flush()

    eval_params = json.loads(args.eval_params)
    try:
        import torch
        from cellpose import models

        use_gpu = bool(args.gpu)
        if use_gpu and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        model = models.CellposeModel(gpu=use_gpu, pretrained_model=args.pretrained)
        if (
            use_gpu
            and torch.cuda.is_available()
            and os.environ.get("PARACELL_TORCH_COMPILE", "1") != "0"
            and hasattr(torch, "compile")
            and torch.cuda.get_device_capability(0)[0] >= 8
            and hasattr(model, "net")
        ):
            try:
                model.net = torch.compile(model.net, mode="default")
            except Exception:
                pass
    except Exception as exc:  # noqa: BLE001
        send(
            {
                "ready": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
        return 1
    try:
        from importlib.metadata import version as _pkg_version

        cp_version = _pkg_version("cellpose")
    except Exception:  # noqa: BLE001
        cp_version = "unknown"
    send({"ready": True, "cellpose_version": cp_version})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "shutdown":
                return 0
            if cmd != "segment":
                raise ValueError(f"unknown cmd {cmd!r}")
            send(_segment(model, req, args.batch_size, eval_params))
        except Exception as exc:  # noqa: BLE001
            send(
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
