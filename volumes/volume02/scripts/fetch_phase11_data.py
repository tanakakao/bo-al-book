"""Download and verify the exact public sources used for the three E09 cases."""
import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from fetch_corn import SHA256 as CORN_SHA, URL as CORN_URL, fetch as fetch_corn

SOURCES = {
    "concrete.zip": ("https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip",
                     "dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7"),
    "wine.zip": ("https://archive.ics.uci.edu/static/public/186/wine+quality.zip",
                 "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4"),
    "corn.mat": (CORN_URL, CORN_SHA),
}


def source_bytes(directory, name):
    path = directory/name
    data = path.read_bytes()
    if sha256(data).hexdigest() != SOURCES[name][1]:
        raise ValueError(f"source digest mismatch for {name}")
    return data


def fetch_all(directory):
    directory.mkdir(parents=True,exist_ok=True)
    for name,(url,digest) in SOURCES.items():
        path = directory/name
        if name == "corn.mat":
            fetch_corn(path)
        elif not path.exists():
            with urlopen(url,timeout=40) as response:
                content = response.read(2_000_000)
            if sha256(content).hexdigest() != digest:
                raise ValueError(f"downloaded source digest mismatch for {name}")
            path.write_bytes(content)
        source_bytes(directory,name)
        print(f"{name} {digest}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    fetch_all(parser.parse_args().directory)
