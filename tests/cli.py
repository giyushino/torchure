"""
tests for torchure/cli.py, the `torchure` command.

run:
    uv run tests/cli.py

the dispatcher is called in process with an argv list. a subcommand is shown
to reach the right module by asking for --help: the module's own parser
prints its flags and exits 0, and each command is checked for a flag only
that module has. no checkpoint, config or process group is needed.
"""

import contextlib
import importlib.util
import io
import subprocess
import sys
import tomllib
import types
from pathlib import Path

from torchure import cli

ROOT = Path(__file__).resolve().parent.parent

# command -> (module it must dispatch to, a flag only that module's parser has)
EXPECTED = {
    "train": ("torchure.train.train", "--stop-after"),
    "eval": ("torchure.inference.eval_ppl", "--num-batches"),
    "eval-tasks": ("torchure.inference.eval_tasks", "--num-fewshot"),
    "chat": ("torchure.inference.chat", "--kv-cache"),
    "generate-diffusion": ("torchure.inference.diffusion_generate", "--gen-len"),
    "generate-image": ("torchure.inference.image_generate", "--guidance"),
    "export": ("torchure.inference.export", "--format"),
    "import": ("torchure.models.hf_import", "--load-only"),
    "tokenize": ("torchure.dataloader.tokenize_shards", "--shard-tokens"),
    "sync-wandb": ("torchure.train.sync_wandb", "--follow"),
    "profile-overlap": ("torchure.profiling.overlap", "--analyze"),
    "dpg": ("torchure.dpg.train", "--output-dir"),
}

# a module that imports an optional extra before it parses its flags
NEEDS = {"generate-image": "PIL"}


def call(argv):
    """run the dispatcher; returns (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli.main(argv)
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


def test_help_is_light():
    # a fresh interpreter, because the tests below import torch. --help has
    # to list the commands without importing torch or any module behind them
    script = (
        "import sys\n"
        "from torchure.cli import main\n"
        "code = main(['--help'])\n"
        "heavy = sorted(m for m in sys.modules if m == 'torch' or m == 'numpy' "
        "or (m.startswith('torchure.') and m != 'torchure.cli'))\n"
        "assert not heavy, heavy\n"
        "sys.exit(code)\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    for command in cli.COMMANDS:
        assert f"  {command} " in done.stdout, f"--help does not list {command}"


def test_module_entry():
    # `python -m torchure.cli` is what torchrun -m needs
    done = subprocess.run(
        [sys.executable, "-m", "torchure.cli", "--help"], capture_output=True, text=True, cwd=ROOT,
    )
    assert done.returncode == 0 and "usage: torchure <command>" in done.stdout, done.stderr


def test_table_matches():
    # every command but the reserved `config` is covered below, and the
    # table points at the module this file expects
    assert set(cli.COMMANDS) == set(EXPECTED) | {"config"}
    for command, (module, _) in EXPECTED.items():
        assert cli.COMMANDS[command][0] == module, command


def test_no_command_and_unknown():
    code, out, err = call([])
    assert code == 2 and "usage: torchure" in err and not out
    code, out, err = call(["trian", "--config", "x.json"])
    assert code == 2 and "unknown command `trian`" in err and "did you mean `train`" in err
    code, out, err = call(["--version"])
    assert code == 0 and out.startswith("torchure ")


def test_subcommand_help_reaches_module():
    for command, (_, flag) in EXPECTED.items():
        before = list(sys.argv)
        extra = NEEDS.get(command)
        if extra and importlib.util.find_spec(extra) is None:
            # reached the module, which wants its extra before it parses
            try:
                cli.main([command, "--help"])
            except ModuleNotFoundError as e:
                assert e.name == extra, f"{command}: missing {e.name}, expected {extra}"
            else:
                raise AssertionError(f"{command} --help ran without {extra}")
            assert sys.argv == before, f"{command} left sys.argv changed"
            continue
        code, out, err = call([command, "--help"])
        assert code == 0, f"{command} --help exited {code}: {err[-300:]}"
        assert flag in out, f"{command} --help did not print {flag}: reached the wrong parser"
        assert sys.argv == before, f"{command} left sys.argv changed"


def test_missing_required_flag_is_the_modules_error():
    # the error comes from the module's parser, not from the dispatcher
    code, out, err = call(["train"])
    assert code == 2 and "--config" in err
    code, out, err = call(["export", "--config", "x.json"])
    assert code == 2 and "--out" in err


def test_argv_passes_through_untouched():
    import torchure.train.train as train

    seen = []
    real = train.main
    train.main = lambda: seen.append(list(sys.argv))
    try:
        rest = ["--config", "a b.json", "--steps", "3", "--", "-x", "--help"]
        before = list(sys.argv)
        assert cli.main(["train", *rest]) == 0
        assert seen == [["torchure train", *rest]], seen
        assert sys.argv == before
    finally:
        train.main = real


def with_config_module(module, argv):
    real = sys.modules.get("torchure.config")
    sys.modules["torchure.config"] = module
    try:
        return call(argv)
    finally:
        if real is None:
            del sys.modules["torchure.config"]
        else:
            sys.modules["torchure.config"] = real


def test_config_reserved():
    # no main(): a message, not a traceback
    bare = types.ModuleType("torchure.config")
    code, out, err = with_config_module(bare, ["config", "--resolve", "x.json"])
    assert code == 2 and "no config tool" in err and "Traceback" not in err

    # main() that reads sys.argv
    seen = []
    reads_argv = types.ModuleType("torchure.config")
    reads_argv.main = lambda: seen.append(list(sys.argv))
    code, _, _ = with_config_module(reads_argv, ["config", "--resolve", "x.json"])
    assert code == 0 and seen == [["torchure config", "--resolve", "x.json"]], seen

    # main(argv) that is handed the list, and whose int is the exit code
    takes_argv = types.ModuleType("torchure.config")
    takes_argv.main = lambda argv: seen.append(argv) or 3
    code, _, _ = with_config_module(takes_argv, ["config", "--resolve", "x.json"])
    assert code == 3 and seen[-1] == ["--resolve", "x.json"]


def test_config_real_module():
    # whatever torchure.config is in this tree: its tool if it has one,
    # the message if not. never a crash
    import torchure.config as config

    code, out, err = call(["config", "--help"])
    if callable(getattr(config, "main", None)):
        assert code == 0, err[-300:]
    else:
        assert code == 2 and "no config tool" in err


def test_pyproject_script():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["scripts"] == {"torchure": "torchure.cli:main"}


TESTS = [
    test_help_is_light,
    test_module_entry,
    test_table_matches,
    test_no_command_and_unknown,
    test_subcommand_help_reaches_module,
    test_missing_required_flag_is_the_modules_error,
    test_argv_passes_through_untouched,
    test_config_reserved,
    test_config_real_module,
    test_pyproject_script,
]


if __name__ == "__main__":
    failed = []
    for test in TESTS:
        try:
            test()
            print(f"[{test.__name__}] PASS")
        except AssertionError as e:
            print(f"[{test.__name__}] FAIL: {e}")
            failed.append(test.__name__)
        except Exception as e:  # noqa: BLE001
            print(f"[{test.__name__}] ERROR: {type(e).__name__}: {e}")
            failed.append(test.__name__)
    raise SystemExit(1 if failed else 0)
