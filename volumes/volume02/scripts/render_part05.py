"""Render Part 5 with its planned chapter numbers."""
import argparse
from pathlib import Path
from standalone_part import render_part


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render_part("part05", args.output, range(22, 27), ("part3.bib", "part5.bib", "part2.bib"), "e05")
