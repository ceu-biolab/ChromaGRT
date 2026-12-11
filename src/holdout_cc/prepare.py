"""Prepare the published hold-out ZIP for checkpoint evaluation."""

import sys

from src.holdout_cc.kfold import main


if __name__ == "__main__":
    main(["prepare", *sys.argv[1:]])
