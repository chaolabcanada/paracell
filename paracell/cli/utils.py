from typing import Optional
import typer


def confirmation_message(force: bool, message: Optional[str] = None):
    """Prompts the user for confirmation if --force wasn't passed in."""
    if force:
        return
    
    if message is None:
        message = "Are you sure you want to continue?"

    typer.confirm(
        message,
        abort=True,
        default=False
    )
