"""Useful constants for the CLI."""

import typer

FORCE_ARGUMENT = typer.Option(
    False,
    "--force",
    help="Skip confirmation"
)

DEFAULT_TYPER_ARGUMENTS = {
  "pretty_exceptions_enable": False
}
