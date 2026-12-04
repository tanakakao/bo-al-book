"""Render Part 6 with its planned chapter numbers."""
import argparse
from pathlib import Path
from standalone_part import render_part


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render_part("part06", args.output, range(27, 31), ("part6.bib",), "e06")
