"""Execute notebooks and save verified outputs."""

import argparse
from pathlib import Path
import os
import subprocess
import sys

import nbformat


def execute_in_process(notebook):
    from ipykernel.inprocess.manager import InProcessKernelManager

    manager = InProcessKernelManager()
    manager.start_kernel()
    client = manager.client()
    client.start_channels()
    try:
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            message_id = client.execute(cell.source, allow_stdin=False, stop_on_error=True)
            reply = client.get_shell_msg(timeout=15)["content"]
            outputs = []
            while True:
                message = client.get_iopub_msg(timeout=15)
                if message["parent_header"].get("msg_id") != message_id:
                    continue
                kind = message["msg_type"]
                if kind == "status" and message["content"]["execution_state"] == "idle":
                    break
                if kind in {"display_data", "execute_result", "stream", "error"}:
                    outputs.append(nbformat.v4.output_from_msg(message))
                if kind == "clear_output":
                    outputs.clear()
            if reply["status"] != "ok":
                errors = [o for o in outputs if o.output_type == "error"]
                raise RuntimeError("\n".join(errors[0].traceback) if errors else str(reply))
            cell.outputs = outputs
            cell.execution_count = reply["execution_count"]
    finally:
        client.stop_channels()
        manager.shutdown_kernel()


def execute(path, in_process):
    notebook = nbformat.read(path, as_version=4)
    if in_process:
        os.chdir(path.parent)
        execute_in_process(notebook)
    else:
        from nbclient import NotebookClient

        NotebookClient(
            notebook, timeout=180, kernel_name="python3",
            resources={"metadata": {"path": str(path.parent)}},
        ).execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    count = sum(cell.cell_type == "code" for cell in notebook.cells)
    print(f"{path.name}: {count} code cells passed", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-process", action="store_true",
                        help="Use a Jupyter kernel without TCP or Unix-domain sockets.")
    parser.add_argument("--part", choices=("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "all"), default="all",
                        help="Select a single part or all parts.")
    parser.add_argument("--one", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one is not None:
        execute(args.one.resolve(), args.in_process)
        return
    root = Path(__file__).resolve().parents[1]
    patterns = {"1": ("N0[1-3]",), "2": ("N0[4-6]",), "3": ("N0[7-9]",),
                "4": ("N10", "N1[12]"), "5": ("N1[3-5]",), "6": ("N1[6-8]",), "7": ("N19", "N2[01]"), "8": ("N2[23]",), "9": ("N24",), "10": ("N2[5-8]",),
                "all": ("N0[1-9]", "N1[0-9]", "N2[0-8]")}[args.part]
    notebooks = sorted(path for pattern in patterns
                       for path in (root / "notebooks").glob(f"{pattern}_*.ipynb"))
    expected = {"all": 28, "8": 2, "9": 1, "10": 4}.get(args.part, 3)
    if len(notebooks) != expected:
        raise RuntimeError("Notebook set does not match the selected part.")
    for path in notebooks:
        mode = ["--in-process"] if args.in_process else []
        command = [sys.executable, str(Path(__file__).resolve()), *mode, "--one", str(path)]
        subprocess.run(command, check=True, timeout=240)


if __name__ == "__main__":
    main()
