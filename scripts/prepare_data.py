"""Optional training bootstrap. The browser never imports or invokes this module."""

import argparse
import hashlib
import json

from energy import source


def prepare(*, offline=False):
    manifest = source.META / "split.json"
    if not manifest.exists():
        if offline:
            raise FileNotFoundError("No cached split. Fetch the pinned metadata first.")
        listing = json.loads(source._request(source.DIRECTORY_URL))
        payload = source.canonical(source.reduced_manifest(listing))
        if hashlib.sha256(payload).hexdigest() != source.SPLIT_SHA256:
            raise ValueError("Directory snapshot or split does not match the frozen experiment.")
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("xb") as dest:
            dest.write(payload)
    dev, _ = source.access()
    return len(dev)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    scope = cli.add_mutually_exclusive_group()
    scope.add_argument(
        "--download-dev", action="store_true", help="Fetch only verified development files"
    )
    scope.add_argument(
        "--verify-local", action="store_true", help="Verify local metadata and files without network"
    )
    args = cli.parse_args()
    size = prepare(offline=args.verify_local)
    print("Frozen split OK. Development participants:", size)
    if args.download_dev:
        source.fetch()
    elif args.verify_local:
        rows = source.verify_dev()
        print("Local files verified:", len(rows), "LFS:", sum(r["lfs"] for r in rows))
    else:
        print("Metadata only. No survey responses requested.")


if __name__ == "__main__":
    main()
