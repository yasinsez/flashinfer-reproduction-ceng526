"""Fast CPU probe of lmsysorg/sglang:v0.3.4-cu124 exact versions and CLI flags."""

import modal

app = modal.App("flashinfer-probe-v034")

image = modal.Image.from_registry(
    "lmsysorg/sglang:v0.3.4-cu124",
    add_python="3.11",
)


@app.function(image=image, timeout=300)
def probe():
    import subprocess

    cmd = r"""
which python3; python3 --version; /usr/bin/python3 --version || true
find / -maxdepth 3 -name "python3*" 2>/dev/null | head -20
PY=/usr/bin/python3
if [ ! -x "$PY" ]; then PY=$(which python3); fi
echo "Using PY=$PY"
$PY -c "
for mod in ['torch', 'triton', 'flashinfer', 'sglang', 'flash_attn', 'vllm', 'transformers', 'datasets', 'aiohttp']:
    try:
        m = __import__(mod)
        print(f'  {mod:15s}:', getattr(m, '__version__', 'installed'), getattr(m, '__file__', ''))
    except Exception as e:
        print(f'  {mod:15s}: MISSING ({e})')
import torch
print('  CUDA version   :', torch.version.cuda)
"
$PY -m sglang.launch_server --help 2>&1 | grep -iE 'flash|triton|attention|backend|cuda-graph|tp-size|dtype' | head -35
"""
    res = subprocess.run(["bash", "-lc", cmd], text=True, capture_output=True)
    print(res.stdout)
    if res.stderr:
        print("STDERR:", res.stderr[:2000])


@app.local_entrypoint()
def main():
    probe.remote()
