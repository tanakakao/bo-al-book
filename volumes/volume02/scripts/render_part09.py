"""Render Part 9 with its planned chapter numbers."""
import argparse
from pathlib import Path
from standalone_part import render_part


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render_part("part09", args.output, range(41, 46), ("part9.bib", "part7.bib"), "eval10")
