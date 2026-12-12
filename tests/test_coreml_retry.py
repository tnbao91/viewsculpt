import signal
import subprocess
from unittest.mock import Mock

import pytest

from viewsculpt import coreml


def result(
    code=-signal.SIGABRT,
    message=b"MPSGraphTensorData.mm:266: failed assertion shape.count = 0 != strides.count = 4",
):
    return subprocess.CompletedProcess(["runner"], code, stderr=message)


def test_retry_once(monkeypatch, tmp_path):
    run = Mock(side_effect=[result(), result(0, b"")])
    monkeypatch.setattr(coreml.subprocess, "run", run)
    with pytest.warns(RuntimeWarning, match="Retrying once"):
        coreml._run_prediction("exe", "model", tmp_path)
    assert run.call_count == 2
    assert run.call_args_list[0] == run.call_args_list[1]


def test_second_failure_propagates(monkeypatch, tmp_path):
    run = Mock(return_value=result())
    monkeypatch.setattr(coreml.subprocess, "run", run)
    with (
        pytest.warns(RuntimeWarning),
        pytest.raises(subprocess.CalledProcessError) as error,
    ):
        coreml._run_prediction("exe", "model", tmp_path)
    assert run.call_count == 2 and error.value.stderr == result().stderr


@pytest.mark.parametrize("failure", [result(1), result(message=b"unrelated abort")])
def test_other_failure_not_retried(monkeypatch, tmp_path, failure):
    run = Mock(return_value=failure)
    monkeypatch.setattr(coreml.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        coreml._run_prediction("exe", "model", tmp_path)
    assert run.call_count == 1


def test_private_tmpdir(monkeypatch, tmp_path):
    run = Mock(return_value=result(0, b""))
    monkeypatch.setattr(coreml.subprocess, "run", run)
    coreml._run_prediction("exe", "model", tmp_path)
    assert coreml.Path(run.call_args.kwargs["env"]["TMPDIR"]) == tmp_path.resolve()
