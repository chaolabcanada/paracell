"""
Entry point for paracell CLI.
"""
# Import numpy before everything to prevent mkl errors
# in environments using mkl.
import numpy  # noqa: F401

import logging
import typer
from paracell.paralog import get_paralogger, add_default_paralog_handlers
from paracell.cli.loader import load_commands_from_dir

app = typer.Typer(
    pretty_exceptions_enable=False,
    help="Welcome to Paracell, a tool for segmenting, feature extraction, "
    "and analysis of microscopy images."
)

load_commands_from_dir("paracell.cli", app)


@app.callback(invoke_without_command=True)
def on_no_command(ctx: typer.Context):
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit()


def set_up_cli():
    """Run the CLI program."""
    logger = get_paralogger()
    logger.setLevel(logging.DEBUG)
    add_default_paralog_handlers(logger)
    app()


if __name__ == "__main__":
    set_up_cli()
