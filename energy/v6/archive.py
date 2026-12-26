"""Recreate only the two V5 reference models per fold in a clean training checkout."""

import argparse
import os

from ..refine.run import execute
from ..refine.train import Spec
from ..source import ROOT
from .analysis import receipt


def reference_jobs():
    return [
        ("main", fold, Spec("residual", group, 28))
        for group in ("Q1", "F6")
        for fold in ("G1", "G2", "G3", "G4", "G5", "T1", "T2", "T3")
    ]


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=3, choices=range(1, 7))
    args = cli.parse_args()
    execute(reference_jobs(), args.workers)
    print("Recreated the 16 historical reference predictions.", receipt(ROOT))
