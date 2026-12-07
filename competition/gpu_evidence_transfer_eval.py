"""Reproduce the sealed secondary transfer pair through the shared public native evaluator."""

import argparse
from pathlib import Path

from competition import gpu_evidence_reproduce as reproduce
from competition import gpu_evidence_transfer_data as transfer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-protocol", required=True, type=Path)
    parser.add_argument("--adapter", required=True, action="append")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    protocol = reproduce.read_protocol(args.release_protocol, reproduce.parse_adapters(args.adapter))
    registered = protocol["transfer"]
    if (
        registered["sealed_manifest_sha256"] != transfer.SEALED_MANIFEST_SHA256
        or registered["files"] != transfer.SEALED_FILES
    ):
        raise ValueError("Public secondary evaluation must preserve the original sealed content")
    for filename in ("competition/gpu_evidence_transfer_data.py", "competition/gpu_evidence_transfer_eval.py"):
        if reproduce.sha(reproduce.ROOT / filename) != registered["source_sha256"][filename]:
            raise ValueError("The portable transfer source changed")
    raise SystemExit(reproduce.reproduce(args, dataset_kind="transfer", export_dataset=transfer.write_transfer))


if __name__ == "__main__":
    main()
