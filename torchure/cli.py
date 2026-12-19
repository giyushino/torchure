"""
the `torchure` command: one name in front of the module entrypoints.

    torchure train --config configs/examples/qwen3_dense_climbmix.json
    torchure eval --config configs/examples/qwen3_dense_climbmix_ddp.json --step 42000
    torchure export --config ... --step 42000 --out weights.pt

each subcommand hands the rest of the command line, untouched, to the module
it names: `torchure train X` is `python -m torchure.train.train X`, same
flags, same behaviour. `torchure <command> --help` is that module's help.

multi gpu still goes through torchrun, which wants a module or a program:

    torchrun --nproc-per-node 8 -m torchure.cli train --config ...
    torchrun --nproc-per-node 8 --no-python torchure train --config ...

nothing heavy is imported here: the module behind a subcommand (and torch
with it) is imported only once that subcommand is chosen, so `torchure
--help` and a mistyped command answer at once.
"""

import difflib
import sys

# command -> (module, entry, one line of help). entry is the function to
# call, or None for a module whose cli lives under `if __name__ ==
# "__main__"` and so is run the way `python -m` runs it.
COMMANDS = {
    "train": ("torchure.train.train", "main",
              "train from a config; wrap in torchrun for more than one gpu"),
    "eval": ("torchure.inference.eval_ppl", "main",
             "perplexity of a checkpoint on its training or held-out source"),
    "eval-tasks": ("torchure.inference.eval_tasks", "main",
                   "lm-evaluation-harness tasks on a local hf export (extra: eval)"),
    "chat": ("torchure.inference.chat", "main",
             "interactive text continuation from a checkpoint"),
    "generate-diffusion": ("torchure.inference.diffusion_generate", "main",
                           "sample from a masked diffusion lm checkpoint"),
    "generate-image": ("torchure.inference.image_generate", "main",
                       "sample images from a text-to-image dit checkpoint"),
    "export": ("torchure.inference.export", "main",
               "write a checkpoint's weights as one state_dict or an hf directory"),
    "import": ("torchure.models.hf_import", None,
               "load hugging face weights into a torchure model and generate"),
    "tokenize": ("torchure.dataloader.tokenize_shards", "main",
                 "pre-tokenize a raw source into token shards"),
    "sync-wandb": ("torchure.train.sync_wandb", "main",
                   "backfill or follow a run's metrics into w&b (extra: wandb)"),
    "profile-overlap": ("torchure.profiling.overlap", "main",
                        "capture or analyze a comm / compute overlap trace"),
    "dpg": ("torchure.dpg.train", "main",
            "train a synthetic data generator with dataset policy gradients"),
    "config": ("torchure.config", "main",
               "resolve a config and print the reference"),
}


def usage() -> str:
    width = max(map(len, COMMANDS))
    lines = [
        "usage: torchure <command> [args...]",
        "",
        "commands:",
        *(f"  {name:<{width}}  {text}" for name, (_, _, text) in COMMANDS.items()),
        "",
        "`torchure <command> --help` shows that command's flags.",
        "`torchure --version` prints the installed version.",
    ]
    return "\n".join(lines)


def version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("torchure")
    except PackageNotFoundError:  # run from a checkout that was never installed
        return "unknown (not installed)"


def run_config(rest: list[str]) -> int:
    """`torchure config`: reserved for the config tool, which may not exist yet."""
    import importlib
    import importlib.util
    import inspect
    import runpy

    module = importlib.import_module("torchure.config")
    entry = getattr(module, "main", None)
    if callable(entry):
        # main() reading sys.argv and main(argv) are both in use for tools
        # like this; a required positional means it wants the list
        required = [
            p for p in inspect.signature(entry).parameters.values()
            if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        code = entry(rest) if required else entry()
        return code if isinstance(code, int) else 0
    if hasattr(module, "__path__") and importlib.util.find_spec("torchure.config.__main__"):
        runpy.run_module("torchure.config", run_name="__main__")
        return 0
    print(
        "torchure config: this version of torchure has no config tool "
        "(torchure.config defines no main()).\n"
        "a config is still checked when it is loaded: "
        "python -c 'from torchure.config import load_config; load_config(\"<path>\")'",
        file=sys.stderr,
    )
    return 2


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv:
        print(usage(), file=sys.stderr)
        return 2
    command, rest = argv[0], argv[1:]
    if command in ("-h", "--help", "help"):
        print(usage())
        return 0
    if command in ("-V", "--version"):
        print(f"torchure {version()}")
        return 0
    if command not in COMMANDS:
        close = difflib.get_close_matches(command, COMMANDS, n=1)
        hint = f" did you mean `{close[0]}`?" if close else ""
        print(f"torchure: unknown command `{command}`.{hint}\n\n{usage()}", file=sys.stderr)
        return 2

    module, entry, _ = COMMANDS[command]
    # the modules parse sys.argv themselves; argv[0] is what their usage
    # line and error messages print as the program name
    saved = sys.argv
    sys.argv = [f"torchure {command}", *rest]
    try:
        if command == "config":
            return run_config(rest)
        if entry is None:
            import runpy

            # sys.modules["__main__"] stays this program, so argparse names
            # the command `torchure import`, not `python -m <module>`
            runpy.run_module(module, run_name="__main__")
            return 0
        import importlib

        code = getattr(importlib.import_module(module), entry)()
        return code if isinstance(code, int) else 0
    finally:
        sys.argv = saved


if __name__ == "__main__":
    sys.exit(main())
