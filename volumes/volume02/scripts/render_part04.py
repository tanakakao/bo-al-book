"""Render the observation and uncertainty part."""
import argparse
from pathlib import Path
from standalone_part import render_part


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    render_part("part04", parser.parse_args().output, range(17, 22), ("part4.bib", "part7.bib",), "e04")
