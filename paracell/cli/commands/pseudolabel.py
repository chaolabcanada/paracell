cmd_name = "pseudolabel"


def export_cmd(config_path: str):
    """Runs the pseudolabel pipeline. This does segmentation with
    cyto3, for extracting pseudolabel related features. Then cells
    are filtered based on pseudolabelling criteria for if they are
    GFP and the result is put, along with stacked coloured images,
    into the train, test, and holdout folders.
    """
    from paracell.pseudolabel.config import load_config
    from paracell.pseudolabel.pipeline import run_pseudolabel_pipeline

    config = load_config(config_path)
    run_pseudolabel_pipeline(config)
