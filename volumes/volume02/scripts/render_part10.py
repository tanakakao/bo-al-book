"""Render Part 10 with the conclusion and appendix."""
import argparse
from pathlib import Path

from standalone_part import render_part


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render_part(
        "part10", args.output, range(46, 49), ("part10.bib", "part5.bib", "phase2.bib",), ("e09", "e10"),
        (Path("appendices/part10-conclusion.qmd"),),
    )
