"""Run the software checks using temporary artificial data on a CPU."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parent


def check(folder, *args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", *args], cwd=BASE / folder, env=env, check=True)


if __name__ == "__main__":
    check(".", "-m", "unittest", "test_evaluation")
    check("icu", "-m", "unittest", "test_checks")
    check("ct", "-m", "unittest", "discover", "-s", "tests")
    check("icu", "demo.py")
    with TemporaryDirectory() as tmp:
        inputs, outputs = Path(tmp) / "inputs", Path(tmp) / "outputs"
        check("ct", "-m", "bridge5", "demo", "--root", inputs, "--patients", "32", "--seed", "2026")
        check("ct", "-m", "bridge5", "simulate", "--config", "configs/smoke.json",
              "--data-root", inputs, "--out", outputs)
        if not (outputs / "summary.json").is_file():
            raise RuntimeError("Missing synthetic CT summary")
    print("Completed both synthetic demonstrations.")
