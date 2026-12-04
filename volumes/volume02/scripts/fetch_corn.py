"""Fetch the Corn NIR MAT file directly from the distributor."""
import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat

URL = "https://www.eigenvector.com/data/Corn/corn.mat"
SHA256 = "e28fd4be274a54ca57b1f2c67ef5a8bf4981f8314bcc73e4c64836fe658c46b5"


def load_corn(path):
    if sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Corn NIR MAT SHA-256 differs from the recorded source")
    data = loadmat(path, simplify_cells=True)
    spectra, moisture = data["m5spec"]["data"], data["propvals"]["data"][:, 0]
    if spectra.shape != (80, 700) or moisture.shape != (80,) or not np.isfinite(spectra).all() or not np.isfinite(moisture).all():
        raise ValueError("unexpected source data shape or values")
    return spectra, moisture


def fetch(path):
    if not path.exists():
        with urlopen(URL, timeout=30) as conn:
            data = conn.read(2_000_000)
        if sha256(data).hexdigest() != SHA256:
            raise ValueError("downloaded Corn NIR MAT SHA-256 differs from the recorded source")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    load_corn(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    fetch(args.destination)
    print(args.destination, SHA256)
