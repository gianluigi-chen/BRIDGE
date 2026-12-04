"""Offline entry point for five-client matching experiments."""
import argparse
from pathlib import Path

from .config import read_config
from .coordinator import Worker, fresh_directory, run
from .demo import generate


class LocalPeer:
    """Use separate arrays for each client's local updates."""
    def __init__(self, handler):
        self.handler = handler

    def call(self, command, meta=None, tensors=None):
        return self.handler(command, dict(meta or {}), {k: v.copy() for k, v in (tensors or {}).items()})


def main():
    parser = argparse.ArgumentParser(prog="python -m bridge5")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="construct synthetic matching inputs")
    demo.add_argument("--root", required=True)
    demo.add_argument("--patients", type=int, default=32, help="synthetic cases at the smallest client")
    demo.add_argument("--seed", type=int, default=2026)
    sim = sub.add_parser("simulate", help="fit and evaluate the five local clients")
    sim.add_argument("--config", required=True)
    sim.add_argument("--seed", type=int)
    sim.add_argument("--data-root", required=True, type=Path)
    sim.add_argument("--out", required=True, help="new or empty output directory")
    args = parser.parse_args()
    if args.command == "demo":
        generate(args.root, args.patients, args.seed)
        return
    config = read_config(args.config, args.seed)
    root = fresh_directory(args.out)
    peers = {site: LocalPeer(Worker(site, args.data_root / site / "features.csv", config,
                                    root / "private" / site)) for site in config["sites"]}
    result = run(peers, config, root)
    print({method: item["status"] for method, item in result["methods"].items()})


if __name__ == "__main__":
    main()
