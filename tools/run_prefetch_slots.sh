#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
umask 077
exec 3>&1
out=$(mktemp -d "$HOME/vllm-slots-XXXXXXXX")
cd "$out"
finish() {
    rc=$?
    tail -30 run.log >&3 || true
    echo "$rc" > exit-code.txt
    tar --exclude=uv.tar.gz --exclude=uv-x86_64-unknown-linux-gnu -czf "$out.tar.gz" -C "$out" .
    printf '\nExit %s. Results: %s.tar.gz\n' "$rc" "$out" >&3
}
trap finish EXIT
run() {
    base=4d3f03659c0646f923e3dd68edf72817cd533298
    candidate=3ddcf18765b18ade4cf934733698746dce883860
    printf 'base=%s\ncandidate=%s\n' "$base" "$candidate" > revisions.txt
    uname -smr
    if [[ -f "$0" ]]; then cp "$0" launcher.sh; fi
    if [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then export PATH="/usr/lib/wsl/lib:$PATH"; fi
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv || echo "nvidia-smi unavailable, trying PyTorch"
    raw=https://raw.githubusercontent.com/simply-mike/vllm
    file=vllm/model_executor/offloader/prefetch.py
    curl -fsSL --retry 3 "$raw/$base/$file" -o base.py
    curl -fsSL --retry 3 "$raw/$candidate/$file" -o candidate.py
    sha256sum -c <<'HASH'
60dc73558b756461b1469b0aa7da903667e3f569190634c9fe1be05eff09ecb7  base.py
3eb55fa10df0a4962e7bf442bc8f1aacdc436e15054ed63202954c7653d80370  candidate.py
HASH
    if ! command -v uv >/dev/null; then
        curl -fsSL --retry 3 https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-unknown-linux-gnu.tar.gz -o uv.tar.gz
        echo '5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9  uv.tar.gz' | sha256sum -c -
        tar -xzf uv.tar.gz uv-x86_64-unknown-linux-gnu/uv
        export PATH="$out/uv-x86_64-unknown-linux-gnu:$PATH"
        rm uv.tar.gz
    fi
    uv --version
    cat > check.py <<'PYTHON'
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare pinned prefetch.py revisions in isolation, using only PyTorch."""

import ast
import gc
import json
import logging
import sys
from pathlib import Path

import torch

cpu = sys.argv[1:] == ["--cpu"]
device = torch.device("cpu" if cpu else "cuda")
if not cpu and not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable. Check the Windows NVIDIA driver and WSL2.")
print(
    torch.__version__,
    torch.version.cuda,
    "CPU smoke" if cpu else torch.cuda.get_device_name(),
)
logger = logging.getLogger("probe")
logger.info_once = logger.info


# Use the actual offloader and stream logic. Supply the vLLM host services
# normally registered at import time, without building the engine.
def load(label):
    src = Path(label + ".py")
    tree = ast.parse(src.read_text())
    tree.body = [
        n
        for n in tree.body
        if not (
            isinstance(n, ast.ImportFrom)
            and n.module.startswith("vllm")
            or isinstance(n, ast.Import)
            and n.names[0].name.startswith("vllm")
        )
    ]
    ns = dict(
        __name__=__name__,
        BaseOffloader=object,
        init_logger=lambda _: logger,
        should_pin_memory=lambda: True,
        get_dtype_size=lambda dtype: dtype.itemsize,
    )
    exec(compile(tree, str(src), "exec"), ns)
    return ns


lib = torch.library.Library("vllm", "FRAGMENT")
for op, method in [
    ("wait_prefetch", "_wait_for_layer"),
    ("start_prefetch", "_start_prefetch"),
]:
    lib.define(f"{op}(Tensor(a!) input, int idx) -> ()")
    lib.impl(op, lambda x, idx, fn=method: getattr(active, fn)(idx), "CUDA")


def record(**data):
    print(json.dumps(data), flush=True)
    with open("results.jsonl", "a") as out:
        print(json.dumps(data), file=out)


def snapshot():
    if cpu:
        return {}
    torch.cuda.synchronize()
    return dict(
        allocated=torch.cuda.memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
        peak=torch.cuda.max_memory_allocated(),
    )


def measure(ns, label, hybrid, step):
    linear = [("in_proj_qkvz", (12288, 2048)), ("out_proj", (2048, 4096))]
    full = [("qkv_proj", (9216, 2048)), ("o_proj", (2048, 4096))]
    dtype = torch.bfloat16
    layers = [full if hybrid and i % 2 else linear for i in range(24)]
    requests = [
        (i % step, name, torch.empty(shape, dtype=dtype, device="meta"))
        for i, layer in enumerate(layers)
        for name, shape in layer
    ]
    if not cpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    before = snapshot()
    pool_type = ns["StaticBufferPool"]
    if label == "base":
        infos = [
            ns["ParamInfo"](name, t.shape, t.stride(), dtype) for _, name, t in requests
        ]
        pool = pool_type(infos, step, device)
        refs = [
            pool.get_buffer(*info.key, slot)
            for info, (slot, _, _) in zip(infos, requests)
        ]
    else:
        pool = pool_type(device)
        refs = [pool.get_buffer(name, t, slot) for slot, name, t in requests]
    after = snapshot()
    live = sum(t.untyped_storage().nbytes() for t in set(refs))
    record(
        version=label,
        hybrid=hybrid,
        step=step,
        pool=pool.total_bytes,
        live=live,
        before=before,
        after=after,
    )
    if not cpu:
        assert after["allocated"] - before["allocated"] == pool.total_bytes
    assert live == pool.total_bytes or label == "base"
    return pool.total_bytes


class Layer(torch.nn.Module):
    def __init__(self, i):
        super().__init__()
        self.key = "linear" if i % 2 == 0 else "full"
        self.register_parameter(
            self.key,
            torch.nn.Parameter(
                torch.full((256,), float(i + 1), device=device), requires_grad=False
            ),
        )

    def forward(self, x):
        return x * 2 + getattr(self, self.key)


@torch.no_grad()
def replay(ns, label, count):
    global active
    active = ns["PrefetchOffloader"](1, 1, 2)
    layers = active.wrap_modules(Layer(i) for i in range(count))
    active.post_init()
    assert len(active.module_offloaders) == count
    x = torch.zeros(256, device=device)

    def forward():
        y = x
        for layer in layers:
            y = layer(y)
        active.join_after_forward()
        return y

    def check(y, seed):
        expected = seed
        for i in range(count):
            expected = expected * 2 + i + 1
        assert torch.equal(y, torch.full_like(y, expected)), (label, count, seed)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for seed in range(3):
            x.fill_(seed)
            check(forward(), seed)
        active.sync_prev_onload()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = forward()
        for seed in range(3, 35):
            x.fill_(seed)
            graph.replay()
            check(out, seed)
    stream.synchronize()
    record(
        version=label,
        layers=count,
        eager_passed=3,
        graph_passed=32,
        pinned=True,
        pool=active.buffer_pool.total_bytes,
    )
    active = None


versions = {label: load(label) for label in ("base", "candidate")}
for hybrid in (True, False):
    for step in (1, 2, 3, 4):
        a, b = [measure(ns, label, hybrid, step) for label, ns in versions.items()]
        assert a - b == ({2: 116, 4: 232}.get(step, 0) * 2**20 if hybrid else 0)
if not cpu:
    for count in (6, 5):
        for label, ns in versions.items():
            replay(ns, label, count)
            gc.collect()
print("PASS", device)
PYTHON
    uv python install --no-bin 3.13.13
    uv run --no-project --python 3.13.13 --with torch==2.14.0 --with numpy python -u check.py
}
echo "Preparing PyTorch and testing CUDA. Log: $out/run.log"
run >run.log 2>&1
