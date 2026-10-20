"""Local-first reporting options shared by native reproduction entrypoints."""

from argparse import ArgumentParser


def add_reporting_arguments(parser: ArgumentParser) -> None:
    """Use local reporting by default and require explicit opt-in for remote reporting."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--clearml",
        dest="no_clearml",
        action="store_false",
        help="Enable optional ClearML reporting using the profile's project settings",
    )
    group.add_argument(
        "--no-clearml",
        dest="no_clearml",
        action="store_true",
        help="Write local outputs only (default)",
    )
    parser.set_defaults(no_clearml=True)
