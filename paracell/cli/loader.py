import typer
import importlib.resources
import pkgutil


def load_commands_from_dir(package_name: str, app: typer.Typer):
    """
    Dynamically load Typer commands from a package (e.g., `my_package.commands`).
    
    Each module can either have an `app` attribute (for subcommands), or an `export_cmd`
    and `cmd_name` attribute (for single commands).
    """
    commands_package = f"{package_name}.commands"
    modules = [str(p) for p in importlib.resources.files(package_name).iterdir()]

    for module_info in pkgutil.iter_modules(modules):
        module = importlib.import_module(f"{commands_package}.{module_info.name}")
        if hasattr(module, "app"):
            app.add_typer(module.app)
        elif hasattr(module, "export_cmd"):
            app.command(name=module.cmd_name)(module.export_cmd)
