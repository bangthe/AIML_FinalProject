"""Create the project's Python 3.10 virtual environment and install dependencies."""

import os
from pathlib import Path
import subprocess
import sys
import venv


ROOT = Path(__file__).resolve().parent
ENV_DIR = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"
PYTHON_VERSION = (3, 10)


def main():
    if sys.version_info[:2] != PYTHON_VERSION:
        sys.exit(
            f"Python 3.10 is required (found {sys.version.split()[0]}). "
            "Run 'py -3.10 u0_prepare_environment.py' on Windows or "
            "'python3.10 u0_prepare_environment.py' on macOS/Linux."
        )
    if not REQUIREMENTS.is_file():
        sys.exit(f"Missing dependency file: {REQUIREMENTS}")

    relative_python = Path("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env_python = ENV_DIR / relative_python
    try:
        if not env_python.is_file():
            print(f"Creating virtual environment: {ENV_DIR}", flush=True)
            venv.EnvBuilder(with_pip=True).create(ENV_DIR)

        version = subprocess.check_output(
            [str(env_python), "-c", "import sys; print(sys.version.split()[0])"],
            text=True,
        ).strip()
        if not version.startswith("3.10."):
            sys.exit(f"{ENV_DIR} uses Python {version}. Rename it and run this script again.")

        # An interrupted installation can be resumed by running this script again.
        subprocess.run(
            [str(env_python), "-m", "pip", "install", "-r", str(REQUIREMENTS)],
            cwd=ROOT,
            check=True,
        )
        subprocess.run([str(env_python), "-m", "pip", "check"], cwd=ROOT, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Environment setup failed: {error}")

    python_command = f".{os.sep}{ENV_DIR.name}{os.sep}{relative_python}"
    print(f"Ready. Run the demo from the repository root:\n  "
          f"{python_command} scripts/u6_predict.py --input WalkingWithDrill_g04_c02")


if __name__ == "__main__":
    main()
