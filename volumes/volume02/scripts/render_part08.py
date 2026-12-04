"""Render Part 8 with its planned chapter numbers."""
import argparse
from pathlib import Path
from standalone_part import render_part


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render_part("part08", args.output, range(37, 41), ("part8.bib", "part7.bib"), "e08")
