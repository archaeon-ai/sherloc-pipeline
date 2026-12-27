"""An override flag lasts for its command, not for the rest of the process."""

import copy

import pytest
from typer.testing import CliRunner

from sherloc_pipeline.cli import app as cli
from sherloc_pipeline.config import get_config

ALL = ["--model-selection", "ftest", "--trim-pct", "7", "--despike-method", "none", "--allow-missing-background"]


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("flags", [ALL[:2], ALL[2:4], ALL[4:6], ALL[6:], ALL])
def test_overrides_end_with_the_command(flags, fails, monkeypatch):
    config = get_config()
    as_loaded = copy.deepcopy((config.preprocessing, config.fitting))
    sections = config.preprocessing, config.fitting
    seen = []

    class Service:
        def __init__(self, **_):
            pass

        def run_full_pipeline(self, **_):
            seen.append(copy.deepcopy((get_config().preprocessing, get_config().fitting)))
            raise RuntimeError("stop") if fails else SystemExit(0)

    monkeypatch.setattr(cli, "PipelineService", Service)
    command = ["full-pipeline", "0921", "Target", "detail_1"]

    CliRunner().invoke(cli.app, command + flags)
    assert seen[0] != as_loaded  # the command itself runs with its override
    assert get_config() is config
    assert (config.preprocessing, config.fitting) == as_loaded
    assert config.preprocessing is sections[0] and config.fitting is sections[1]

    CliRunner().invoke(cli.app, command)
    assert seen[1] == as_loaded  # and the next command without it
