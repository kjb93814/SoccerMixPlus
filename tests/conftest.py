import subprocess
import sys

import pytest

from soccermixplus import ROOT
from soccermixplus.config import load_config, merge


@pytest.fixture(scope="session")
def example_data(tmp_path_factory):
    directory = tmp_path_factory.mktemp("example")
    script = ROOT / "scripts" / "make_example_data.py"
    subprocess.run([sys.executable, str(script), "--output", str(directory)], check=True)
    return directory


@pytest.fixture(scope="session")
def example_config(example_data):
    def configure(name, output, **model):
        config = load_config(ROOT / "configs" / "example" / f"{name}.json")
        data = {split: str(example_data / split) for split in ("train", "test")}
        return merge(config, {"data": data, "model": model, "output_dir": str(output)})

    return configure
