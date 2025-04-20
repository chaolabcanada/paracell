from typing import Literal
import typer
from paracell.cli.constants import DEFAULT_TYPER_ARGUMENTS, FORCE_ARGUMENT
from paracell.cli.utils import confirmation_message

app = typer.Typer(
    name="regenerate", **DEFAULT_TYPER_ARGUMENTS,
    help="Utility for regenerating analysis pipeline metadata."
)


@app.command("plate_json")
def run_regenerate_plate_json(
    parent_dir: str,
    plate_type: str,
    force: bool = FORCE_ARGUMENT
):
    """Regenerates plate.json file based on the analysis pipeline
    directory it's in.

    Warning:
        Ensure that the analysis has fully completed running before\
        running this command, or you may lose FOV/Wells.

    Args:
        parent_dir (str): Folder containing the analysis data.
        plate_type ("chao_lab" | "cell_painting"): Type of plate.
    """

    plate_type = plate_type.lower()

    if plate_type.lower() not in ["chao_lab", "cell_painting"]:
        raise typer.BadParameter("Invalid plate_type. Must be chao_lab or cell_painting")

    confirmation_message(
        force,
        "This will overwrite the older plate.json. "
        "Ensure that analysis has completed, and the parent_path "
        "is in the analysis folder format. Otherwise, FOVs/Wells "
        "may not be included in the new plate.json. Are you sure you "
        "want to continue?"
    )

    import os
    import json
    from paracell.utils.metadata_repair import regenerate_plate_json

    plate_json_path = os.path.join(parent_dir, "plate.json")
    plate_dict = regenerate_plate_json(parent_dir, plate_type)

    with open(plate_json_path, "w") as file:
        json.dump(plate_dict, file, indent=4)

    print(f"Saved plate.json to {plate_json_path} successfully.")


@app.command("imdata")
def run_regenerate_imdata(parent_dir: str, force: bool = FORCE_ARGUMENT):
    """Regenerates all the _imdata.json files in the parent directory
    based on the parent_dir.

    Using this is recommended after regenerating a plate.json.

    Args:
        parent_dir (str): Directory containing the plate.json file.
    """

    confirmation_message(
        force,
        "This will overwrite existing _imdata.json files. "
        "Are you sure you want to continue?"
    )

    import os
    import json
    from paracell.utils.metadata_repair import regenerate_imdata_json

    plate_json_path = os.path.join(parent_dir, "plate.json")
    with open(plate_json_path, "r") as file:
        plate_dict = regenerate_imdata_json(json.load(file))

    with open(plate_json_path, "w") as file:
        json.dump(plate_dict, file, indent=4)

    print("Successfully regenerated _imdata.json files and updated plate.json.")
