#!/usr/bin/env python3
"""
Create a competition (or its next version) on a leader validator from a spec file.

Usage:
    ADMIN_API_KEY=... python scripts/push_competition.py \\
        --leader-url https://val0.trueperformancenetwork.com competitions/tpn-001.json

    # Next version of an existing competition; closes the live one where the new one starts.
    ADMIN_API_KEY=... python scripts/push_competition.py --leader-url ... \\
        --new-version --close-previous competitions/tpn-001.json

--start-in N sets start_block to the leader's current block + N (handy on localnet).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import requests


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path, help="Path to a competition spec JSON file")
    parser.add_argument("--leader-url", required=True, help="Leader validator base URL")
    parser.add_argument("--start-in", type=int, help="Go live this many blocks after the leader's current block")
    parser.add_argument("--new-version", action="store_true", help="Add the next version of an existing competition")
    parser.add_argument("--close-previous", action="store_true", help="With --new-version: close the live version")
    args = parser.parse_args()

    api_key = os.environ.get("ADMIN_API_KEY")
    if not api_key:
        print("ADMIN_API_KEY env var is required", file=sys.stderr)
        return 1

    base = args.leader_url.rstrip("/")
    spec = json.loads(args.file.read_text())
    if args.start_in is not None:
        spec["start_block"] = requests.get(f"{base}/v1/head", timeout=10).json()["block"] + args.start_in

    if args.new_version:
        url = f"{base}/v1/competitions/{spec['id']}/versions"
        body = {"spec": spec, "close_previous": args.close_previous}
    else:
        url, body = f"{base}/v1/competitions", spec
    resp = requests.post(url, json=body, headers={"Authorization": f"Bearer {api_key}"}, timeout=10)
    if not resp.ok:
        print(f"failed: {resp.status_code} {resp.text}", file=sys.stderr)
        return 1

    created = resp.json()
    print(f"pushed {created['id']} v{created['version']}, live from block {created['start_block']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
