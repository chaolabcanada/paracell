"""Functions for helping with testing paracell methods. Assertions and object creation."""
import math
from typing import List, Optional
import numpy as np
from skimage import draw
from paracell.paradata import FOV, Cell


def assert_cell_has_stats(cell: Cell, props: dict, abs_tol=1e-12):
    """Asserts that a cell has all the statistics inside props within an absolute tolerance."""
    failed_props = {}

    for prop, expected in props.items():
        actual = cell.get_statistic(prop)

        is_float = isinstance(actual, float) or isinstance(expected, float)

        if ((is_float and not math.isclose(actual, expected, abs_tol=abs_tol)) or
            (not is_float and actual != expected)):

            failed_props[prop] = (actual, expected)

    if len(failed_props) == 0:
        return

    err_msg = f"The following properties were not within the absolute tolerance of {abs_tol}:\n"

    for k, (actual, expected) in failed_props.items():
        err_msg += f"- {k} was {actual} but expected {expected}\n"

    assert False, err_msg


def assert_no_prefixed_stats_on_cell(cell: Cell, prefix: str,
                                     exceptions: Optional[List[str]] = None):
    """Ensures that there are no stats on a cell with a specific prefix,
    while ignoring the exceptions.
    Helps check that certain analysis has not been done on a cell.

    Args:
        cell (Cell): Cell to check.
        prefix (str): Prefix to ensure is not on any stat.
        exceptions(List[str], optional): List of allowed stat names to be ignored.
    """

    failed_stats = []

    for stat in cell.to_dict().keys():
        if stat.startswith(prefix) and (stat not in exceptions):
            failed_stats.append(stat)

    if len(failed_stats) == 0:
        return

    err_msg = "The following stats were not expected to be apart of the cell:\n- "
    err_msg += "\n- ".join(failed_stats)
    assert False, err_msg


def create_cell(fov: FOV):
    """Creates a cell with corresponding fov and segments it."""
    cell = Cell(outline_idx=1)
    cell.set_parent_fov(fov)
    cell.update_seg(1)

    return cell


def create_fov_with_round_cell(x: int = 101, y: int = 45, radius: int = 8):
    """Creates an FOV, whos masks has one cell. No channels or cells are constructed."""
    # The disk fn takes a tuple of (y, x).
    cell_fill = draw.disk((y, x), radius=radius)

    masks = np.zeros((2048, 2048))
    masks[cell_fill] = 1

    fov = FOV(prefix="A1--W00001--P00001--Z00002--T00000")
    fov.set_masks(masks)
    fov.set_outlines(empty_img())

    return (fov, cell_fill)


def empty_img():
    """Creates an empty 2048x2048 uint16 image of a position."""
    return np.zeros((2048, 2048), dtype=np.uint16)
