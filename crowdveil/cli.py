"""crowdveil CLI — local utilities (probe + codec decision) and local web dev."""

from __future__ import annotations

import argparse
import json
import sys


def main() -> int:
    parser = argparse.ArgumentParser(prog="crowdveil", description="Selective face privacy for multi-shot video")
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser("probe", help="Probe a video and print metadata + codec decision")
    p.add_argument("video")

    sub.add_parser("version", help="Print version")

    args = parser.parse_args()

    if args.cmd == "version":
        print("crowdveil 0.1.0")
        return 0

    if args.cmd == "probe":
        from .codec import decide_codec
        from .media import probe_video

        try:
            probe = probe_video(args.video)
        except Exception as exc:  # noqa: BLE001
            print(f"error: {exc}", file=sys.stderr)
            return 2

        from .media import normalize_dims

        w, h = normalize_dims(probe)
        decision = decide_codec(w, h, probe.fps)
        print(
            json.dumps(
                {
                    "probe": probe.__dict__,
                    "post_rotation": {"width": w, "height": h},
                    "codec": {
                        "container": decision.container,
                        "video_codec": decision.video_codec,
                        "hw_encoder": decision.hw_encoder,
                        "cpu_encoder": decision.cpu_encoder,
                        "audio_mode": decision.audio_mode,
                        "reason": decision.reason,
                    },
                },
                indent=2,
            )
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
