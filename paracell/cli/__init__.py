"""
Entry point for paracell CLI.
"""

import logging

# Loaded early to prevent MKL errors in some environments.
import numpy  # noqa: F401
import typer

from paracell.cli.loader import load_commands_from_dir
from paracell.paralog import add_default_paralog_handlers, get_paralogger

app = typer.Typer(
    pretty_exceptions_enable=False,
    help="Welcome to Paracell, a tool for segmenting, feature extraction, "
    "and analysis of microscopy images.",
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
