"""Copy the repository licenses into the Python distribution source tree."""

from pathlib import Path
from shutil import copyfile


repository = Path(__file__).resolve().parents[1]
python_project = repository / "bindings" / "python"

# Distinct names prevent collisions with the Rust licenses in the source archive.
for filename in ("LICENSE-MIT", "LICENSE-APACHE"):
    copyfile(repository / filename, python_project / f"{filename}.txt")
