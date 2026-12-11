"""Download pinned checkpoints into the Hugging Face cache.

Usage: python -m abm_replay.download [name ...]
"""

import argparse

from huggingface_hub import snapshot_download

from abm_replay.checkpoints import DEFAULT_CHECKPOINTS, load_checkpoints

FILES = ["*.json", "*.safetensors", "pytorch_model*.bin", "*.txt", "*.model"]


def main() -> None:
    registry = load_checkpoints()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", choices=registry)
    args = parser.parse_args()
    names = args.names or list(DEFAULT_CHECKPOINTS)

    for name in names:
        checkpoint = registry[name]
        print(f"{name}: {checkpoint.repo}@{checkpoint.revision[:12]}", flush=True)
        path = snapshot_download(
            checkpoint.repo, revision=checkpoint.revision, allow_patterns=FILES
        )
        print(f"  -> {path}")


if __name__ == "__main__":
    main()
