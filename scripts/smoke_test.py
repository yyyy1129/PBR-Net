#!/usr/bin/env python
"""Minimal forward-pass check for the released PBR-Net package."""

from __future__ import annotations

import argparse
import pathlib
import sys

import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pbrnet.models import build_pbr_net_compact


class DummyHierarchicalBackbone(nn.Module):
    """Small backbone that mimics four SegFormer-style feature stages."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(128, 320, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(320),
            nn.GELU(),
        )
        self.stage4 = nn.Sequential(
            nn.Conv2d(320, 512, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        c1 = self.stage1(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        return [c1, c2, c3, c4]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--in-channels", type=int, default=15)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--num-classes", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    backbone = DummyHierarchicalBackbone(args.in_channels)
    model = build_pbr_net_compact(backbone, num_classes=args.num_classes).to(device).eval()
    x = torch.randn(args.batch_size, args.in_channels, args.height, args.width, device=device)
    with torch.no_grad():
        y = model(x)
    expected = (args.batch_size, args.num_classes, args.height, args.width)
    if tuple(y.shape) != expected:
        raise RuntimeError(f"Unexpected output shape: got {tuple(y.shape)}, expected {expected}")
    print(f"PBR-Net smoke test passed: input={tuple(x.shape)}, output={tuple(y.shape)}")


if __name__ == "__main__":
    main()
