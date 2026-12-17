"""Check sgl_kernel flash_attn, flashinfer backends, and PyTorch SDPA on Modal H100."""

import modal

app = modal.App("flashinfer-repro-probe2")

image = modal.Image.from_registry(
    "lmsysorg/sglang:v0.4.7.post1-cu124",
    add_python="3.11",
)


@app.function(gpu="H100", image=image, timeout=300)
def probe2():
    import subprocess

    cmd = r"""
    /usr/bin/python3 -c "
import inspect, flashinfer
for name in ['BatchDecodeWithPagedKVCacheWrapper', 'BatchPrefillWithPagedKVCacheWrapper', 'BatchPrefillWithRaggedKVCacheWrapper', 'MultiLevelCascadeAttentionWrapper']:
    cls = getattr(flashinfer, name)
    print(name, '__init__:', inspect.signature(cls.__init__))

try:
    import sgl_kernel
    print('sgl_kernel dir:', [x for x in dir(sgl_kernel) if 'flash' in x.lower() or 'attn' in x.lower()])
    from sgl_kernel import flash_attn as sgl_fa
    print('sgl_kernel.flash_attn:', [x for x in dir(sgl_fa) if 'flash' in x.lower()])
    for fn in ['flash_attn_varlen_func', 'flash_attn_with_kvcache']:
        if hasattr(sgl_fa, fn):
            print(' ', fn, inspect.signature(getattr(sgl_fa, fn)))
except Exception as e:
    print('sgl_kernel.flash_attn err:', e)

try:
    import sglang
    print('sglang version:', getattr(sglang, '__version__', 'ok'))
except Exception as e:
    print('sglang err:', e)
"
    """
    res = subprocess.run(["bash", "-lc", cmd], text=True, capture_output=True)
    print(res.stdout)
    if res.stderr:
        print("STDERR:", res.stderr)


@app.local_entrypoint()
def main():
    probe2.remote()
