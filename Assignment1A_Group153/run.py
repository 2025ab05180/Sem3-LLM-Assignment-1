import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from traitlets.config import Config


def export(path, nb):
    from src.report import publish

    publish(nb)
    nbformat.write(nb, path)
    config = Config()
    config.HTMLExporter.embed_images = True
    html, _ = HTMLExporter(config=config).from_notebook_node(nb)
    path.with_suffix(".html").write_text(html, encoding="utf-8")


def main():
    root = Path(__file__).resolve().parent
    os.chdir(root)
    path = root / "Assignment1A.ipynb"
    nb = nbformat.read(path, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    client = NotebookClient(nb, kernel_name="python3", timeout=7200, allow_errors=False)

    def completed(cell, cell_index, execute_reply):
        nbformat.write(nb, path)
        print(f"{cell.id}: {execute_reply['content']['status']}", flush=True)

    client.on_cell_executed = completed
    client.execute()
    export(path, nb)


if __name__ == "__main__":
    main()
