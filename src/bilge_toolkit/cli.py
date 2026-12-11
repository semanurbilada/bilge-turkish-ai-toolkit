"""Türkçe terminal komutları."""

import typer

from . import __version__

app = typer.Typer(help="Türkçe modelleri yerel bilgisayarda kurun, çalıştırın ve ölçün.")


@app.callback(invoke_without_command=True)
def root(version: bool = typer.Option(False, "--version", help="Sürümü gösterir.")) -> None:
    if version:
        typer.echo(__version__)
        raise typer.Exit()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
