"""Execute both project notebooks with the selected Python interpreter."""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from nbclient import NotebookClient
import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ("01_ingest_eda", "02_cuda_training")
RELEASE_NOTEBOOK = "03_build_release"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=(*NOTEBOOKS, RELEASE_NOTEBOOK, "04_refresh"))
    args = parser.parse_args()
    runtime = ROOT / ".runtime"
    kernels = runtime / "kernels"
    kernel_path = kernels / "proadai"
    kernel_path.mkdir(parents=True, exist_ok=True)
    (runtime / "jupyter").mkdir(exist_ok=True)
    os.environ["JUPYTER_RUNTIME_DIR"] = str(runtime / "jupyter")
    os.environ["IPYTHONDIR"] = str(runtime / "ipython")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    jupyter_paths = [str(runtime)]
    if os.environ.get("JUPYTER_PATH"):
        jupyter_paths.append(os.environ["JUPYTER_PATH"])
    os.environ["JUPYTER_PATH"] = os.pathsep.join(jupyter_paths)
    (kernel_path / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Product Risk Python", "language": "python",
    }), encoding="utf-8")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "evaluation" / "runs" / run_id
    output.mkdir(parents=True)
    os.environ["PROADAI_RUN_DIR"] = str(output)
    print(f"Run outputs: {output}", flush=True)
    for name in (args.only,) if args.only else NOTEBOOKS:
        notebook = nbformat.read(ROOT / "notebooks" / f"{name}.ipynb", as_version=4)
        print(f"Executing {name}", flush=True)
        client = NotebookClient(notebook, kernel_name="proadai", timeout=10800 if name in (RELEASE_NOTEBOOK, "04_refresh") else 900,
                                resources={"metadata": {"path": str(ROOT)}})
        try:
            client.execute()
        finally:
            nbformat.write(notebook, output / f"{name}.ipynb")
        for cell in notebook.cells:
            for result in cell.get("outputs", []):
                if result.output_type == "stream" and result.name == "stdout":
                    print(result.text, end="" if result.text.endswith("\n") else "\n", flush=True)
    print("Notebook run completed.", flush=True)


if __name__ == "__main__":
    main()
