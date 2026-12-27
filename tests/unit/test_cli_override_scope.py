"""An override flag lasts for its command, not for the rest of the process."""

import contextvars
import copy
import sys
import threading

import pytest
from typer.testing import CliRunner

from sherloc_pipeline.cli import app as cli
from sherloc_pipeline.config import begin_command_config, get_config

ALL = ["--model-selection", "ftest", "--trim-pct", "7", "--despike-method", "none", "--allow-missing-background"]


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("flags", [ALL[:2], ALL[2:4], ALL[4:6], ALL[6:], ALL])
def test_overrides_end_with_the_command(flags, fails, monkeypatch):
    config = get_config()
    as_loaded = copy.deepcopy((config.preprocessing, config.fitting))
    sections = config.preprocessing, config.fitting
    seen, callbacks = [], []

    class Service:
        def __init__(self, **_):
            pass

        def run_full_pipeline(self, **_):
            seen.append(copy.deepcopy((get_config().preprocessing, get_config().fitting)))
            callbacks.append(contextvars.copy_context())  # as loop.call_soon() keeps it
            raise RuntimeError("stop") if fails else SystemExit(0)

    monkeypatch.setattr(cli, "PipelineService", Service)
    command = ["full-pipeline", "0921", "Target", "detail_1"]

    CliRunner().invoke(cli.app, command + flags)
    assert seen[0] != as_loaded  # the command itself runs with its override
    assert get_config() is config
    assert callbacks[0].run(get_config) is config
    assert (config.preprocessing, config.fitting) == as_loaded
    assert config.preprocessing is sections[0] and config.fitting is sections[1]

    CliRunner().invoke(cli.app, command)
    assert seen[1] == as_loaded  # and the next command without it


@pytest.mark.parametrize("command", [
    ["process-new", "no-such-folder"],
    ["plot", "--sol", "921", "--target", "Target", "--scan", "detail_1", "--points", "no-number"],
])
def test_overrides_end_with_the_other_commands(command):
    config = get_config()
    as_loaded = copy.deepcopy((config.preprocessing, config.fitting))
    result = CliRunner().invoke(cli.app, command + ["--despike-method", "modz"])
    assert result.exit_code != 0 and "Despike method override: modz" in result.output
    assert get_config() is config and (config.preprocessing, config.fitting) == as_loaded


@pytest.mark.parametrize("first_ends_first", [True, False])
def test_overlapping_commands_keep_their_own_overrides(first_ends_first, monkeypatch):
    config = get_config()
    as_loaded = copy.deepcopy((config.preprocessing, config.fitting))
    started, may_end, seen = {}, {}, {}

    class Service:
        def __init__(self, **_):
            self.config = get_config()

        def run_full_pipeline(self, *, target, **_):
            started[target].set()
            assert may_end[target].wait(30)
            assert get_config() is self.config
            seen[target] = copy.deepcopy((self.config.preprocessing, self.config.fitting))
            raise SystemExit(0)

    monkeypatch.setattr(cli, "PipelineService", Service)

    def command(target, *flags):
        started[target], may_end[target] = threading.Event(), threading.Event()
        # Not CliRunner: it swaps sys.stdout for the whole process.
        args = ["full-pipeline", "0921", target, "detail_1", *flags]

        def run():
            with pytest.raises(SystemExit):
                cli.app(args)

        thread = threading.Thread(target=run)
        thread.start()
        assert started[target].wait(30)
        return target, thread

    def end(target, thread):
        may_end[target].set()
        thread.join(30)
        assert not thread.is_alive()

    first = command("First", "--model-selection", "ftest", "--trim-pct", "7")
    second = command("Second", "--model-selection", "aicc", "--despike-method", "none")
    plain = command("Plain")
    for running in (first, second) if first_ends_first else (second, first):
        end(*running)
        assert (config.preprocessing, config.fitting) == as_loaded
    end(*plain)

    def expected(selection, **preprocessing):
        pre, fit = copy.deepcopy(as_loaded)
        fit["parsimony"]["model_selection"] = selection
        for key, value in preprocessing.items():
            pre[key] = {**pre[key], **value} if isinstance(value, dict) else value
        return pre, fit

    assert seen["First"] == expected("ftest", trim_mean_baseline_pct=0.07)
    assert seen["Second"] == expected("aicc", despike={"method": "none"})
    assert seen["Plain"] == as_loaded
    assert get_config() is config and (config.preprocessing, config.fitting) == as_loaded


def test_a_command_may_end_while_its_config_is_read():
    """End the command just before each line of get_config() in turn."""
    shared = get_config()

    def read(end_before):
        command = contextvars.copy_context()
        end = command.run(begin_command_config)
        own = command.run(get_config)
        callback = command.run(contextvars.copy_context)
        line = 0

        def trace(frame, event, _):
            nonlocal line
            if frame.f_code is not get_config.__code__:
                return None
            if event == "line":
                line += 1
                if line == end_before:
                    command.run(end)
            return trace

        before = sys.gettrace()
        sys.settrace(trace)
        try:
            got = callback.run(get_config)
        finally:
            sys.settrace(before)
        assert got is own or got is shared
        return got is own, line

    kept, lines = read(end_before=0)
    assert kept and lines >= 3
    results = [read(end_before=n)[0] for n in range(1, lines + 1)]
    assert results[0] is False  # it ended before the read
    assert results[-1] is True  # it ended after the read
