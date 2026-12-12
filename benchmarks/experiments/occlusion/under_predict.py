"""Single retry for a transient abort from the local Core ML runner."""

import signal
import subprocess
import sys

from research_maps import predict


def guarded(view, model):
    try:
        predict(view, model)
        return False
    except subprocess.CalledProcessError as err:
        if err.returncode != -signal.SIGABRT:
            raise
        print(
            f"Core ML aborted for {view.name}. Retrying once.",
            file=sys.stderr,
            flush=True,
        )
        predict(view, model)
        return True
