"""Run the upstream CIFAR-10 schedule, then evaluate the final checkpoint."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs/cifar10_full_gpu"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()
    if min(args.gpu, args.workers) < 0:
        parser.error("--gpu and --workers must be nonnegative")
    data, output = args.data.resolve(), args.output.resolve()
    model = output / "cifar10_dsh12.pt"
    codes = output / "test_codes.npz"
    device = f"cuda:{args.gpu}"
    download = [] if args.no_download else ["--download"]
    repo = Path(__file__).resolve().parent

    def run(*command):
        subprocess.run([sys.executable, "-u", "-m", "dsh", *map(str, command)], cwd=repo, check=True)

    try:
        run("train", "--dataset", "cifar10", "--root", data, *download,
            "--device", device, "--workers", args.workers, "--bits", 12,
            "--steps", 70000, "--batch-size", 200, "--lr", 0.001,
            "--margin", 24, "--tradeoff", 0.01, "--seed", 42,
            "--log-every", 100, "--save-every", 10000, "--test-interval", 2000,
            "--output", model)
        run("extract", "--checkpoint", model, "--root", data, "--split", "test",
            "--batch-size", 100, "--device", device, "--workers", args.workers, "--output", codes)
        run("eval", "--query", codes, "--output", output / "metrics_original.json")
        run("eval", "--query", codes, "--exclude-self", "--output", output / "metrics_exclude_self.json")
    except subprocess.CalledProcessError as error:
        return error.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
