"""The ``distortkit`` parser for the CLI reference page.

The long examples that ``freeze --help`` prints in its epilog are plain text for a terminal; reStructuredText would misread
their ``*`` and indentation, so the reference page uses the same parser without epilogs (the examples are in the guides).
"""
import argparse

from distortkit.cli import build_parser


def parser():
    p = build_parser()
    for action in p._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                sub.epilog = None
    return p
