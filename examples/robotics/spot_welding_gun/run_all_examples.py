"""
Run ALL spot-welding gun example scripts in this folder, one after the other.

Each example is executed in a fresh Python process to avoid global state
issues (e.g. rerun, simulation handles, visualization). --prim_path is
forwarded only to the examples that declare it: visualize_rerun takes no
arguments. Without --prim_path, every example uses its default prim path,
"/World/spot_welding_gun_modelled".

The gun is simulated in Isaac Sim only, so Isaac Sim must be running with the
telekinesis.isaacsim.bridge extension enabled and the timeline playing. A
prim path that is not in the stage is loaded from the gun's USD asset.

Examples run in order: visualization first, then the connection examples, and
the electrode motions and the weld last. Any example not listed in RUN_ORDER
is appended alphabetically.

By default, the name of the next example is printed and execution pauses
until Enter is pressed, so you can watch each one individually. Pass
``--non-interactive`` to run straight through instead.

Note: visualize_rerun spawns a Rerun viewer window.

Usage:
    python run_all_examples.py [--prim_path <PRIM_PATH>] [--non-interactive]
"""

import argparse
import pathlib
import subprocess
import sys
import time
from loguru import logger

# Pause between examples, giving the simulation time to settle and the
# previous process time to release its connection.
DELAY_BETWEEN_EXAMPLES_S = 2

# Execution order, relative to this file's directory. Files not listed here run
# afterwards, in alphabetical order.
RUN_ORDER = [
    "visualize_rerun",
    "connection_and_disconnection",
    "is_connected",
    "shutdown",
    "open",
    "close",
    "move",
    "weld",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run all spot-welding gun example scripts in this directory"
    )
    parser.add_argument(
        "--examples_dir",
        type=pathlib.Path,
        default=None,
        help="Directory containing example scripts (defaults to this file's directory)",
    )
    parser.add_argument("--prim_path", type=str, default=None,
                        help='Isaac Sim gun prim path, e.g. "/World/spot_welding_gun_modelled"')
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Run straight through without pausing for Enter before each example",
    )
    return parser.parse_args()


def collect_examples(examples_dir: pathlib.Path) -> list[pathlib.Path]:
    """
    Collect runnable example scripts, ordered by RUN_ORDER.

    This runner itself, private modules and empty placeholder files are skipped.
    """
    this_file = pathlib.Path(__file__).resolve()

    candidates = {}
    for f in examples_dir.glob("*.py"):
        if f.resolve() == this_file or f.name.startswith("_"):
            continue
        if f.stat().st_size == 0:
            logger.warning(f"Skipping empty example: {f.name}")
            continue
        candidates[f.stem] = f

    ordered = [candidates.pop(name) for name in RUN_ORDER if name in candidates]
    ordered.extend(candidates[name] for name in sorted(candidates))
    return ordered


def supported_args(example_file: pathlib.Path,
                   connection_args: list[tuple[str, str]]) -> list[str]:
    """
    Select the connection arguments an example actually declares.

    visualize_rerun takes no arguments, so passing it a flag would make
    argparse exit with an error.
    """
    source = example_file.read_text(encoding="utf-8")

    selected = []
    for flag, value in connection_args:
        if flag in source:
            selected += [flag, value]
    return selected


def run_example_in_subprocess(example_file: pathlib.Path,
                              connection_args: list[tuple[str, str]]) -> bool:
    """
    Run a single example script in a fresh Python process.

    Returns True if successful, False otherwise.
    """
    cmd = [sys.executable, str(example_file),
           *supported_args(example_file, connection_args)]

    logger.info(f"Executing: {' '.join(cmd)}")

    result = subprocess.run(cmd)

    return result.returncode == 0


def main():
    args = parse_args()
    examples_dir = args.examples_dir

    if examples_dir is None:
        examples_dir = pathlib.Path(__file__).parent

    connection_args = []
    if args.prim_path is not None:
        connection_args.append(("--prim_path", args.prim_path))

    example_files = collect_examples(examples_dir)

    if not example_files:
        logger.error(f"No example scripts found in: {examples_dir}")
        sys.exit(1)

    logger.info(f"Found {len(example_files)} examples in: {examples_dir}")

    failed = []
    passed = []

    for idx, example_file in enumerate(example_files, start=1):
        example_name = example_file.stem

        logger.info("=" * 80)
        logger.info(f"[{idx}/{len(example_files)}] Next example: {example_name}")

        if not args.non_interactive:
            input("Press Enter to run it (Ctrl+C to abort)... ")

        logger.info(f"[{idx}/{len(example_files)}] Running example: {example_name}")

        ok = run_example_in_subprocess(example_file, connection_args)

        if ok:
            passed.append(example_name)
            logger.success(f"Completed: {example_name} ({len(passed)}/{len(example_files)} passed)")
        else:
            logger.error(f"FAILED: {example_name} ({len(passed)}/{len(example_files)} passed)")
            failed.append(example_name)

        time.sleep(DELAY_BETWEEN_EXAMPLES_S)

    logger.info("=" * 80)

    if failed:
        logger.warning(
            f"Examples passed: {len(passed)}/{len(example_files)}. "
            f"Examples failed: {len(failed)}/{len(example_files)}"
        )
        for name in failed:
            logger.warning(f"  - {name}")
        sys.exit(1)

    logger.success(
        f"All examples completed successfully 🎉 ({len(passed)}/{len(example_files)} passed)"
    )
    sys.exit(0)


if __name__ == "__main__":
    main()
