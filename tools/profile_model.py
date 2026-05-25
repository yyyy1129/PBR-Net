#!/usr/bin/env python
"""Quick parameter counter for PBR-Net with the dummy backbone."""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.smoke_test import DummyHierarchicalBackbone
from pbrnet.models import build_pbr_net_compact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-channels", type=int, default=15)
    parser.add_argument("--num-classes", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = build_pbr_net_compact(
        DummyHierarchicalBackbone(args.in_channels),
        num_classes=args.num_classes,
    )
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total / 1e6:.3f} M")
    print(f"Trainable parameters: {trainable / 1e6:.3f} M")


if __name__ == "__main__":
    main()
