from __future__ import annotations

import pytest
import torch


@pytest.fixture(
    params=[
        pytest.param(torch.device("cpu"), id="cpu"),
        pytest.param(
            torch.device("cuda"),
            id="cuda",
            marks=[pytest.mark.cuda],
        ),
    ]
)
def torch_device(request: pytest.FixtureRequest) -> torch.device:
    if request.param.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return request.param
