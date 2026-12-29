"""
Utilities for regenerating analysis metadata such as plate.json and _imdata.json.
"""

import csv
import json
import os
import uuid
from pathlib import Path
from typing import Dict, Optional

from paracell.config import PlateType
from paracell.paralog import get_paralogger


def well_from_fov_prefix(fov_prefix: str, plate_type: PlateType) -> str:
    """Get the well name from an FOV prefix.

    Args:
        fov_prefix (str)
        plate_type (PlateType): Either a chao_lab or cell_painting plate.

    Returns:
        str: Well name.
    """

    if plate_type == "chao_lab":
        well = fov_prefix[: fov_prefix.index("--")]
    elif plate_type == "cell_painting":
        well = fov_prefix.rsplit("_", 2)[1]
    elif plate_type in ("generic", "auto"):
        if "--" in fov_prefix:
            well = fov_prefix[: fov_prefix.index("--")]
        else:
            from paracell.discovery import _extract_well_name

            well = _extract_well_name(fov_prefix)
    else:
        raise ValueError(f"Invalid plate_type {plate_type} supplied.")

    return well


def _try_get_fov_uuid_from_cells_csv(cells_csv_path: str, fov_prefix: str) -> Optional[str]:
    logger = get_paralogger()
    if not os.path.exists(cells_csv_path):
        return None

    try:
        with open(cells_csv_path, "r", newline="", encoding="utf-8", errors="replace") as file:
            reader = csv.reader(file)
            header = next(reader, None)
            if not header:
                return None

            try:
                prefix_index = header.index("METADATA__FOV_Prefix")
                uuid_index = header.index("METADATA__FOV_UUID")
            except ValueError:
                return None

            # These files are typically per-FOV, so the first data row is usually sufficient.
            first_row = next(reader, None)
            if first_row and len(first_row) == len(header):
                if first_row[prefix_index] == fov_prefix and first_row[uuid_index]:
                    return first_row[uuid_index]

        return None
    except Exception:
        logger.warning("Failed to parse cells csv at %s.", cells_csv_path)
        return None


def get_fov_uuid(
    cells_csv_path: str,
    fov_prefix_to_uuid: Dict[str, str],
    fov_prefix: str,
) -> str:
    """Gets the FOV UUID.

    This prioritizes that inside the _cells.csv file. If that file
    doesn't exist, it will search the fov_prefix_to_uuid mapping. If
    that also doesn't contain the UUID, a random one will be generated.

    Note:
        A warning will be raised if the UUID of the cells and the\
        mapping does not match, or a random one needs to be generated,

    Args:
        cells_csv_path (str): Path to the _cells.csv file.
        fov_prefix_to_uuid (Dict[str, str]): Mapping of FOV prefixes\
            to UUIDs.
        fov_prefix (str): FOV prefix.

    Returns:
        str: String representation of a UUID.
    """
    logger = get_paralogger()
    fov_uuid = _try_get_fov_uuid_from_cells_csv(cells_csv_path, fov_prefix)

    # Try getting it from the old plate.json
    if fov_uuid is None:
        fov_uuid = fov_prefix_to_uuid.get(fov_prefix, None)
    elif fov_prefix in fov_prefix_to_uuid and fov_prefix_to_uuid[fov_prefix] != fov_uuid:
        logger.warning(
            "FOV %s UUID in cells.csv differs from that of plate.json. "
            "The cells.csv FOV UUID is prioritized.",
            fov_prefix,
        )

    # None found so generate one.
    if fov_uuid is None:
        logger.warning("No UUID found for FOV %s.", fov_prefix)
        fov_uuid = str(uuid.uuid4())

    return fov_uuid


def _update_cells_csv_prefix(csv_path: str, new_prefix: str) -> None:
    logger = get_paralogger()
    temp_path = None

    try:
        with open(csv_path, "r", newline="", encoding="utf-8", errors="replace") as file:
            reader = csv.reader(file)
            header = next(reader, None)
            if not header:
                logger.warning("Empty cells csv at %s.", csv_path)
                return

            try:
                prefix_idx = header.index("METADATA__FOV_Prefix")
            except ValueError:
                logger.warning(
                    "METADATA__FOV_Prefix column missing in %s. Skipping prefix update.", csv_path
                )
                return

            temp_path = f"{csv_path}.tmp"
            with open(temp_path, "w", newline="", encoding="utf-8") as temp_file:
                writer = csv.writer(temp_file)
                writer.writerow(header)
                for row in reader:
                    if len(row) > prefix_idx:
                        row[prefix_idx] = new_prefix
                    writer.writerow(row)

        os.replace(temp_path, csv_path)
    except Exception as exc:
        logger.warning("Failed to update cells csv prefix for %s: %s", csv_path, exc)
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _update_imdata_json(
    imdata_path: str,
    new_prefix: str,
    new_csv_path: Optional[str],
    new_seg_path: Optional[str],
    parent_dir: str,
) -> None:
    logger = get_paralogger()
    try:
        with open(imdata_path, "r") as file:
            fov_dict = json.load(file)
    except Exception as exc:
        logger.warning("Failed to read imdata json at %s: %s", imdata_path, exc)
        return

    fov_dict["METADATA__Prefix"] = new_prefix
    fov_dict["METADATA__ParentPath"] = parent_dir
    fov_dict["METADATA__ImageLevelOutputPath"] = imdata_path

    if new_csv_path is not None:
        fov_dict["METADATA__CSVOutputPath"] = new_csv_path
    if new_seg_path is not None:
        fov_dict["METADATA__SegOutputPath"] = new_seg_path

    try:
        with open(imdata_path, "w") as file:
            json.dump(fov_dict, file, indent=4)
    except Exception as exc:
        logger.warning("Failed to update imdata json at %s: %s", imdata_path, exc)


def _get_seg_extension(
    old_seg_path: Optional[str],
    parent_dir: str,
    old_prefix: str,
) -> Optional[str]:
    if old_seg_path:
        _, ext = os.path.splitext(old_seg_path)
        ext = ext.lower()
        if ext in [".npz", ".npy"]:
            return ext

    if os.path.exists(os.path.join(parent_dir, f"{old_prefix}_seg.npz")):
        return ".npz"
    if os.path.exists(os.path.join(parent_dir, f"{old_prefix}_seg.npy")):
        return ".npy"

    return None


def rename_plate(
    parent_dir: str,
    plate_type: PlateType,
    new_plate_name: str,
) -> dict:
    """Rename a plate in an analysis output folder.

    For cell_painting plates, this also updates FOV prefixes, renames the
    per-FOV output files, and refreshes related metadata in plate.json,
    _imdata.json, and _cells.csv.

    Args:
        parent_dir (str): Folder containing the analysis outputs and plate.json.
        plate_type (PlateType): Type of plate.
        new_plate_name (str): New name for the plate.

    Returns:
        dict: Updated plate.json data.
    """
    logger = get_paralogger()

    if not new_plate_name:
        raise ValueError("new_plate_name cannot be empty.")

    parent_dir = str(Path(parent_dir).resolve())
    plate_json_path = os.path.join(parent_dir, "plate.json")

    if not os.path.exists(plate_json_path):
        raise FileNotFoundError(f"plate.json not found at {plate_json_path}.")

    with open(plate_json_path, "r") as file:
        plate_dict = json.load(file)

    plate_dict["METADATA__Name"] = new_plate_name

    if plate_type != "cell_painting":
        logger.info("rename_plate only updates METADATA__Name for %s plates.", plate_type)
        return plate_dict

    rename_ops = []
    fov_updates = []
    dest_paths = set()

    wells = plate_dict.get("Wells", [])
    for well in wells:
        well_name = well.get("METADATA__Name")
        for fov in well.get("FOVs", []):
            old_prefix = fov.get("METADATA__Prefix")
            if not old_prefix:
                logger.warning("Skipping FOV with missing prefix in plate.json.")
                continue

            try:
                _, prefix_well, site = old_prefix.rsplit("_", 2)
            except ValueError as exc:
                raise ValueError(f"Invalid cell_painting prefix format: {old_prefix}") from exc

            if well_name and prefix_well != well_name:
                logger.warning(
                    "Prefix well mismatch for %s: %s != %s.", old_prefix, prefix_well, well_name
                )

            if well_name:
                new_prefix = f"{new_plate_name}_{well_name}_{site}"
            else:
                new_prefix = f"{new_plate_name}_{prefix_well}_{site}"

            csv_old = os.path.join(parent_dir, f"{old_prefix}_cells.csv")
            csv_new = os.path.join(parent_dir, f"{new_prefix}_cells.csv")
            imdata_old = os.path.join(parent_dir, f"{old_prefix}_imdata.json")
            imdata_new = os.path.join(parent_dir, f"{new_prefix}_imdata.json")

            seg_ext = _get_seg_extension(
                fov.get("METADATA__SegOutputPath"),
                parent_dir,
                old_prefix,
            )

            csv_exists = os.path.exists(csv_old)
            imdata_exists = os.path.exists(imdata_old)

            if csv_exists and csv_old != csv_new:
                rename_ops.append((csv_old, csv_new))
            if imdata_exists and imdata_old != imdata_new:
                rename_ops.append((imdata_old, imdata_new))

            for ext in [".npz", ".npy"]:
                seg_old = os.path.join(parent_dir, f"{old_prefix}_seg{ext}")
                seg_new = os.path.join(parent_dir, f"{new_prefix}_seg{ext}")
                if os.path.exists(seg_old) and seg_old != seg_new:
                    rename_ops.append((seg_old, seg_new))

            new_csv_path = None
            if fov.get("METADATA__CSVOutputPath") is not None or csv_exists:
                new_csv_path = csv_new
                if not csv_exists:
                    logger.warning("Expected cells csv missing at %s.", csv_old)

            new_imdata_path = None
            if fov.get("METADATA__ImageLevelOutputPath") is not None or imdata_exists:
                new_imdata_path = imdata_new
                if not imdata_exists:
                    logger.warning("Expected imdata json missing at %s.", imdata_old)

            new_seg_path = None
            if seg_ext is not None:
                new_seg_path = os.path.join(parent_dir, f"{new_prefix}_seg{seg_ext}")

            fov["METADATA__Prefix"] = new_prefix
            fov["METADATA__ParentPath"] = parent_dir
            if new_csv_path is not None:
                fov["METADATA__CSVOutputPath"] = new_csv_path
            if new_seg_path is not None:
                fov["METADATA__SegOutputPath"] = new_seg_path
            if new_imdata_path is not None:
                fov["METADATA__ImageLevelOutputPath"] = new_imdata_path

            fov_updates.append(
                {
                    "old_prefix": old_prefix,
                    "new_prefix": new_prefix,
                    "csv_path": new_csv_path,
                    "seg_path": new_seg_path,
                    "imdata_path": new_imdata_path,
                }
            )

    for old_path, new_path in rename_ops:
        if os.path.exists(new_path):
            raise FileExistsError(f"Destination already exists: {new_path}")
        if new_path in dest_paths:
            raise FileExistsError(f"Duplicate destination detected: {new_path}")
        dest_paths.add(new_path)

    for old_path, new_path in rename_ops:
        os.replace(old_path, new_path)

    for update in fov_updates:
        csv_path = update["csv_path"]
        if csv_path and os.path.exists(csv_path):
            _update_cells_csv_prefix(csv_path, update["new_prefix"])

        imdata_path = update["imdata_path"]
        if imdata_path and os.path.exists(imdata_path):
            _update_imdata_json(
                imdata_path,
                update["new_prefix"],
                update["csv_path"],
                update["seg_path"],
                parent_dir,
            )

    return plate_dict


def regenerate_plate_json(
    parent_dir: str,
    plate_type: PlateType,
) -> dict:
    """Regenerate a plate.json dict.

    Assumptions:
        - The parent_dir is in the structure of Paracell analysis\
        outputs and the seg files exist.
        - Analysis has been COMPLETED. FOVs/wells may be lost if\
        analysis isn't done.

    Note:
        It's recommended to have the old plate.json, some metadata\
        will be lost otherwise.

    Args:
        parent_dir (str): Folder containing the seg files.
        plate_type (PlateType): Type of plate.

    Returns:
        dict: New plate.json as a dict.
    """
    logger = get_paralogger()
    old_plate_dict = {}
    well_name_to_uuid = {}
    fov_prefix_to_uuid = {}

    # Convert parent dir to absolute path.
    parent_dir = str(Path(parent_dir).resolve())
    plate_json_path = os.path.join(parent_dir, "plate.json")

    if os.path.exists(plate_json_path):
        with open(plate_json_path, "r") as file:
            # For overwriting corrupt files.
            try:
                old_plate_dict = json.load(file)
            except json.decoder.JSONDecodeError:
                logger.warning("Unable to parse original plate.json. Possible corrupt file?")

    if "METADATA__UUID" in old_plate_dict:
        plate_uuid = old_plate_dict["METADATA__UUID"]
    else:
        logger.warning("Missing plate.json or plate uuid. Regenerating.")
        plate_uuid = str(uuid.uuid4())

    old_wells = old_plate_dict["Wells"] if "Wells" in old_plate_dict else []
    for well_name in old_wells:
        well_name_to_uuid[well_name["METADATA__Name"]] = well_name["METADATA__UUID"]

        for fov in well_name["FOVs"]:
            fov_prefix_to_uuid[fov["METADATA__Prefix"]] = fov.get("METADATA__UUID", None)

    wells = {}

    # Read the FOVs from the seg files.
    for seg_file in sorted(os.listdir(parent_dir)):
        if not seg_file.endswith("_seg.npy") and not seg_file.endswith("_seg.npz"):
            continue

        fov_prefix = seg_file.rsplit("_seg.np", 1)[0]

        well_name = well_from_fov_prefix(fov_prefix, plate_type)

        # Add the FOVs and wells if they don't exist.
        if well_name not in wells:
            wells[well_name] = {}

        if fov_prefix in wells[well_name]:
            continue
        cells_csv_path = os.path.join(parent_dir, f"{fov_prefix}_cells.csv")

        fov_uuid = get_fov_uuid(
            cells_csv_path,
            fov_prefix_to_uuid,
            fov_prefix,
        )

        # Add FOV metadata
        im_data_path = os.path.join(parent_dir, f"{fov_prefix}_imdata.json")
        if not os.path.exists(im_data_path):
            im_data_path = None

        if well_name_to_uuid.get(well_name, None) is None:
            logger.warning("UUID not found for well %s. Creating a new one.", well_name)
            well_uuid = str(uuid.uuid4())
            well_name_to_uuid[well_name] = well_uuid
        else:
            well_uuid = well_name_to_uuid[well_name]

        wells[well_name][fov_prefix] = {
            "METADATA__UUID": fov_uuid,
            "METADATA__Prefix": fov_prefix,
            "METADATA__ParentPath": parent_dir,
            "METADATA__ImageLevelOutputPath": im_data_path,
            "METADATA__CSVOutputPath": cells_csv_path,
            "METADATA__SegOutputPath": os.path.join(parent_dir, seg_file),
            "METADATA__Well": well_uuid,
            "METADATA__Plate": plate_uuid,
        }

    # Generate the final plate dict.
    plate_dict = {
        "METADATA__UUID": plate_uuid,
        "METADATA__Name": old_plate_dict.get("METADATA__Name", None),
        "METADATA__CreationTime": old_plate_dict.get("METADATA__CreationTime", None),
        "METADATA__ParentDir": parent_dir,
        "METADATA__NumWells": len(wells),
    }

    well_dicts = []
    for i, (well_name, fovs) in enumerate(wells.items()):
        well_dict = {
            "METADATA__UUID": well_name_to_uuid[well_name],
            "METADATA__Name": well_name,
            "METADATA__Location": i,
            "FOVs": list(fovs.values()),
        }

        well_dicts.append(well_dict)

    plate_dict["Wells"] = well_dicts

    return plate_dict


def regenerate_imdata_json(plate_dict: dict) -> dict:
    """
    Regenerates all the imdata.json files using the plate.json
    dict. plate.json is modified in place and returned.
    """

    parent_dir = plate_dict["METADATA__ParentDir"]

    for well in plate_dict["Wells"]:
        for fov in well["FOVs"]:
            im_data_path = fov.get("METADATA__ImageLevelOutputPath", None)

            if im_data_path is None:
                fov_prefix = fov["METADATA__Prefix"]
                im_data_path = os.path.join(parent_dir, f"{fov_prefix}_imdata.json")
                fov["METADATA__ImageLevelOutputPath"] = im_data_path

            # Save the imdata
            with open(im_data_path, "w") as file:
                json.dump(fov, file, indent=4)

    return plate_dict
