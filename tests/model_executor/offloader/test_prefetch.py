# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.offloader.prefetch import (
    StaticBufferPool,
    _get_next_prefetch_index,
)

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.parametrize(
    ("module_count", "prefetch_step", "expected_targets"),
    [
        (3, 1, [1, 2, 0]),
        (3, 2, [2, 1, 0]),
        (4, 2, [2, 3, 0, 1]),
        (5, 2, [2, 3, 4, 1, 0]),
        (3, 3, [0, 1, 2]),
        (3, 4, [1, 2, 0]),
    ],
)
def test_next_prefetch_index_preserves_slot_ownership(
    module_count: int,
    prefetch_step: int,
    expected_targets: list[int],
) -> None:
    targets = [
        _get_next_prefetch_index(index, prefetch_step, module_count)
        for index in range(module_count)
    ]

    assert targets == expected_targets
    if prefetch_step < module_count:
        assert all(
            target % prefetch_step == index % prefetch_step
            for index, target in enumerate(targets)
        )


def test_static_buffer_pool_allocates_only_used_slots():
    pool = StaticBufferPool(torch.device("cpu"))
    source = torch.empty(3, 2).t()
    first = pool.get_buffer("linear", source, 0)
    second = pool.get_buffer("full", source, 1)
    assert pool.get_buffer("linear", source, 0) is first
    assert first.stride() == source.stride()
    assert pool.total_bytes == first.nbytes + second.nbytes

    # A parameter shared by both layer types still needs separate slots.
    assert pool.get_buffer("linear", source, 1) is not first
    assert pool.total_bytes == 3 * source.nbytes
