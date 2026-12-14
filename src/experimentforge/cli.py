"""ExperimentForge command line interface."""

import json

import typer

from experimentforge.config import Settings

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Operate the ExperimentForge research system."""


@app.command("validate-config")
def validate_config() -> None:
    """Validate configuration without exposing secrets."""
    settings = Settings()
    typer.echo(
        json.dumps(
            {
                "environment": settings.env,
                "provider": settings.provider,
                "hosted_enabled": settings.hosted_enabled,
                "hosted_budget_usd": settings.hosted_lifetime_budget_usd,
                "workspace_root": str(settings.workspace_root),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    app()
