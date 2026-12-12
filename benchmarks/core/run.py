"""Evaluate finished native exports without executing their producers."""

import sys

from viewsculpt.cli import main

if __name__ == "__main__":
    main(["evaluate", *sys.argv[1:]])
