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
    if [[ ${1:-} == --model || ${1:-} == --timing ]]; then
        export SLOTS_MODE="$1"
        export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_WSL2_ENABLE_PIN_MEMORY=1
        export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1
        export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
        cat > model.py <<'PYTHON'
import importlib.metadata
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

timing = os.environ.get("SLOTS_MODE") == "--timing"


def execute(i, label):
    cmd = [sys.executable, "-u", __file__, label, str(i)]
    if not timing or not shutil.which("nvidia-smi"):
        subprocess.run(cmd, check=True)
        return
    fields = "timestamp,index,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu"
    with open(f"gpu-{i}.csv", "w") as log:
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,nounits",
             "--loop-ms=500"], stdout=log, stderr=subprocess.STDOUT)
        try:
            subprocess.run(cmd, check=True)
        finally:
            if monitor.poll() is None:
                monitor.send_signal(signal.SIGINT)
                try:
                    monitor.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    monitor.kill()
                    monitor.wait()
    if Path(log.name).stat().st_size < 150:
        print("GPU telemetry unavailable or incomplete:", log.name)


if len(sys.argv) == 1:
    runs = []
    order = "AA" + "ABBA" + "BAAB" + "AA" if timing else "ABBA"
    for i, variant in enumerate(order):
        label = "base" if variant == "A" else "candidate"
        print(f"Starting run {i + 1}/{len(order)}: {label}", flush=True)
        execute(i, label)
        runs.append(json.loads(Path(f"run-{i}.json").read_text()))
    for r in runs:
        assert r["tokens"] == runs[0]["tokens"], "Greedy output mismatch"
        assert r["inputs"] == runs[0]["inputs"], "Prompt mismatch"
        assert r["layouts"] == runs[0]["layouts"], "Offloaded layouts differ"
    pairs = [(0, 1), (3, 2)]
    if timing:
        pairs = [(2, 3), (5, 4), (7, 6), (8, 9)]
        summary = []
        for i, j in [(0, 1), *pairs, (10, 11)]:
            for length in (96, 192):
                def total(run, field):
                    return sum(t for t, ids in zip(run[field], run["tokens"], strict=True)
                               if len(ids) == length)

                row = dict(first=i, second=j, comparison=order[i]+order[j], length=length)
                for key in ("seconds", "prefill", "decode"):
                    row[key] = 100 * (1 - total(runs[j], key) / total(runs[i], key))
                summary.append(row)
                print("Time saved (%)", row)
        Path("summary.json").write_text(json.dumps(summary, indent=2))
    for i, j in pairs:
        a, b = runs[i], runs[j]
        saved = {k: (a[k] - b[k]) / 2**20 for k in ("pool", "peak", "reserved_peak")}
        print("MiB saved (base - candidate)", saved)
        assert saved["pool"] > 0, "No reduction in pool size"
    print("PASS model: identical tokens and smaller pool. Inspect peaks and timings separately.")
    sys.exit(0)

label, index = sys.argv[1:]
# Load exactly one validated file in this process without editing the installed wheel.
name = "vllm.model_executor.offloader.prefetch"
dist = importlib.metadata.distribution("vllm")
original = Path(dist.locate_file(name.replace(".", "/") + ".py"))
assert original.read_bytes() == Path("base.py").read_bytes(), "Wheel baseline differs"
source = Path(label + ".py").resolve()


class PrefetchFinder:
    def find_spec(self, fullname, path, target=None):
        if fullname == name:
            return importlib.util.spec_from_file_location(name, source)


sys.meta_path.insert(0, PrefetchFinder())
import torch
from vllm import LLM, SamplingParams
from vllm.model_executor.offloader import get_offloader, should_pin_memory

assert Path(sys.modules[name].__file__).resolve() == source
assert torch.cuda.is_available() and should_pin_memory()
revision = "2fc06364715b967f1860aea9cf38778875588b17"
print(label, source, dist.version, torch.__version__, torch.cuda.get_device_name())
llm = LLM(
    model="Qwen/Qwen3.5-0.8B", revision=revision, tokenizer_revision=revision,
    language_model_only=True, dtype="bfloat16", enforce_eager=True,
    max_model_len=512, max_num_seqs=1, max_num_batched_tokens=512,
    enable_prefix_caching=False, gpu_memory_utilization=0.70,
    kv_cache_memory_bytes=512 * 2**20,
    offload_group_size=2, offload_num_in_group=1, offload_prefetch_step=2,
    offload_params={"in_proj_qkvz", "out_proj", "qkv_proj", "o_proj"},
    seed=42, generation_config="vllm", disable_log_stats=not timing,
)
off = get_offloader()
assert len(off.module_offloaders) == 12 and off.buffer_pool is not None
layouts = [{n: list(p._cpu_storage.shape) for n, p in m._param_offloaders.items()}
           for m in off.module_offloaders]
print("Pool bytes", off.buffer_pool.total_bytes, "layouts", layouts)
assert all(len(row) == 2 for row in layouts)
prompts = ["Explain how a CPU cache works in three steps.",
           "Write a Python function that merges two sorted lists.",
           "Почему зимой дни короче, чем летом?"]
lengths = (96, 192) if timing else (96,)
params = {n: SamplingParams(temperature=0, max_tokens=n, ignore_eos=True,
                            detokenize=False) for n in lengths}
cases = [(prompt, n) for n in lengths for prompt in prompts]


def generate(prompt, n):
    return llm.generate([prompt], params[n], use_tqdm=False)[0]


for prompt, n in cases:
    generate(prompt, n)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
result = dict(label=label, revision=revision, pool=off.buffer_pool.total_bytes,
              layouts=layouts, ready=torch.cuda.memory_allocated(),
              inputs=[], tokens=[], seconds=[], prefill=[], decode=[], intervals=[])
for prompt, n in cases * 2:
    wall = time.time()
    start = time.perf_counter()
    response = generate(prompt, n)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    result["seconds"].append(elapsed)
    result["intervals"].append([wall, time.time()])
    ids = list(response.outputs[0].token_ids)
    assert len(ids) == n
    result["inputs"].append(response.prompt_token_ids)
    result["tokens"].append(ids)
    if timing:
        m = response.metrics
        assert m and 0 < m.scheduled_ts < m.first_token_ts < m.last_token_ts, m
        result["prefill"].append(m.first_token_ts - m.scheduled_ts)
        result["decode"].append(m.last_token_ts - m.first_token_ts)
result.update(peak=torch.cuda.max_memory_allocated(),
              reserved_peak=torch.cuda.max_memory_reserved(),
              tps=sum(map(len, result["tokens"])) / sum(result["seconds"]))
Path(f"run-{index}.json").write_text(json.dumps(result))
print(label, "generation peak MiB", result["peak"] / 2**20, "end-to-end tok/s", result["tps"])
PYTHON
        uv python install --no-bin 3.13.13
        uv run --no-project --python 3.13.13 --with vllm==0.35.0 python -u model.py
        return
    fi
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
run "$@" >run.log 2>&1
