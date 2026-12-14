from typer.testing import CliRunner

from experimentforge.cli import app


def test_validate_config_uses_offline_defaults() -> None:
    result = CliRunner().invoke(app, ["validate-config"])
    assert result.exit_code == 0
    assert '"provider": "mock"' in result.stdout
    assert '"hosted_enabled": false' in result.stdout
