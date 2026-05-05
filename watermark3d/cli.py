from __future__ import annotations

import argparse
import json
from pathlib import Path

from .mesh import load_mesh, save_mesh
from .watermark import WatermarkConfig, bit_error_rate, embed_watermark, extract_watermark


def main() -> None:
    parser = argparse.ArgumentParser(description="3D vertex-index interval watermarking")
    subparsers = parser.add_subparsers(dest="command", required=True)

    embed = subparsers.add_parser("embed", help="embed bits into one mesh")
    embed.add_argument("input")
    embed.add_argument("output")
    embed.add_argument("--bits", required=True)
    embed.add_argument("--repeats", type=int, default=5)
    embed.add_argument("--metadata", help="optional JSON metadata output path")

    extract = subparsers.add_parser("extract", help="extract bits from one mesh")
    extract.add_argument("input")
    extract.add_argument("--bit-count", type=int, required=True)
    extract.add_argument("--repeats", type=int, default=5)
    extract.add_argument("--expected", help="optional expected bit string for BER reporting")

    args = parser.parse_args()
    cfg = WatermarkConfig(repeats=args.repeats)

    if args.command == "embed":
        mesh = load_mesh(args.input)
        watermarked = embed_watermark(mesh, args.bits, cfg)
        save_mesh(watermarked, args.output)
        if args.metadata:
            Path(args.metadata).write_text(
                json.dumps(
                    {"bits": args.bits, "bit_count": len(args.bits), "repeats": args.repeats},
                    indent=2,
                ),
                encoding="utf-8",
            )
    elif args.command == "extract":
        mesh = load_mesh(args.input)
        observed = extract_watermark(mesh, args.bit_count, cfg)
        print(observed)
        if args.expected:
            print(f"BER={bit_error_rate(args.expected, observed):.6f}")


if __name__ == "__main__":
    main()
