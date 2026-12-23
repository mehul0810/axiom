"""Compare Core ML policies for one frozen Axiom 65M SwiGLU block."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / 'local/pilot65/foundation/model.safetensors'
CHECKSUM = '32a4a1f86338eb88c3918424b79a892122b3f0b7139e10088d4bc76a48f71ef8'
LIMIT = .01
SEED = 2801
STEPS = 32
SIZES = (1, 32, 256)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def matrices(path):
    if sha(path) != CHECKSUM:
        raise ValueError('Expected the original local Axiom 65M pilot')
    with path.open('rb') as stream:
        n = int.from_bytes(stream.read(8), 'little')
        header = json.loads(stream.read(n))

        def read(key, shape):
            info = header[f'layers.0.{key}.weight']
            lo, hi = info['data_offsets']
            if info['dtype'] != 'F32' or tuple(info['shape']) != shape:
                raise ValueError('Unexpected projection')
            stream.seek(8+n+lo)
            return np.frombuffer(stream.read(hi-lo), dtype='<f4').reshape(shape)

        return read('gate', (3456,640)), read('down', (640,1728))


def inputs(size):
    x = np.random.default_rng(SEED + size).standard_normal((4,size,640), dtype=np.float32)
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-5)


def reference(x, gate, down):
    a, b = np.split(x @ gate.T, 2, axis=-1)
    return (a / (1 + np.exp(-a)) * b) @ down.T


def parity(actual, expected):
    actual, expected = [np.asarray(x, dtype=np.float64) for x in (actual, expected)]
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('Invalid shape or nonfinite output')
    delta = actual - expected
    def lengths(x):
        return np.linalg.norm(x.reshape(len(x), -1), axis=1)
    norm = lengths(expected)
    if not np.all(norm > 0):
        raise ValueError('Zero reference')
    errors = lengths(delta) / norm
    return dict(max_abs=float(np.max(np.abs(delta))), relative_l2=errors.tolist(),
                passed=bool(np.all(errors <= LIMIT)))


def compile_block(ct, folder, size, gate, down):
    from coremltools.converters.mil import Builder as mb
    a, b = np.split(gate, 2)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1,640,1,size))], opset_version=ct.target.macOS13)
    def block(features):
        left = mb.conv(x=features, weight=a[:,:,None,None])
        right = mb.conv(x=features, weight=b[:,:,None,None])
        product = mb.mul(x=mb.silu(x=left), y=right)
        return mb.conv(x=product, weight=down[:,:,None,None], name='result')

    model = ct.convert(block, convert_to='mlprogram', minimum_deployment_target=ct.target.macOS13,
                       compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    package = folder/'projection.mlpackage'
    model.save(str(package))
    return ct.models.utils.compile_model(str(package), destination_path=str(folder/'projection.mlmodelc'))


def preferences(ct, compiled, unit):
    plan = ct.models.compute_plan.MLComputePlan.load_from_path(str(compiled), unit)
    result = []
    for op in plan.model_structure.program.functions['main'].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage:
            result.append([op.operator_name, type(usage.preferred_compute_device).__name__])
    return result


def schedule():
    # Each of four inputs goes first on each policy equally often.
    for i in range(STEPS):
        yield i % 4, (0,1) if (i//4) % 2 == 0 else (1,0)


def profile(ct, folder, size, gate, down):
    x = inputs(size)
    expected = reference(x, gate, down)
    batches = [dict(features=np.ascontiguousarray(z.T[None,:,None,:])) for z in x]
    compiled = compile_block(ct, folder, size, gate, down)
    units = [ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.CPU_AND_NE]
    preferred = {u.name: preferences(ct, compiled, u) for u in units}
    models = [ct.models.CompiledMLModel(str(compiled), compute_units=u) for u in units]

    def predict(idx, case):
        outputs = models[idx].predict(batches[case])
        return outputs['result'][0,:,0,:].T.copy()

    # One untimed prediction per input and policy doubles as a warmup.
    cpu, allowed = [np.stack([predict(i,j) for j in range(4)]) for i in range(2)]
    checks = dict(cpu_vs_fp32=parity(cpu,expected), eligible_vs_fp32=parity(allowed,expected),
                  eligible_vs_cpu=parity(allowed,cpu))
    samples = {u.name: [] for u in units}
    for case, order in schedule():
        for idx in order:
            start = time.perf_counter_ns()
            predict(idx,case)
            samples[units[idx].name].append((time.perf_counter_ns()-start)/1e6)
    latency = {key: dict(median_ms=float(np.median(v)), p95_ms=float(np.percentile(v,95)),
                         samples_ms=v) for key,v in samples.items()}
    return dict(positions=size, input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                parity=checks, latency=latency, plan_preferences=preferred)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    path = parser.parse_args().output
    if path.exists() or path.is_symlink() or not path.parent.is_dir() or path.suffix != '.json':
        parser.error('Choose a new JSON report in an existing directory')
    gate, down = matrices(WEIGHTS)
    import coremltools as ct
    result = dict(script_sha256=sha(Path(__file__)), checkpoint_sha256=CHECKSUM, seed=SEED,
                  coremltools=ct.__version__, numpy=np.__version__, macOS=platform.mac_ver()[0],
                  device=subprocess.check_output(['/usr/sbin/sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
                  relative_l2_limit=LIMIT, precision='FLOAT16', runs=[])
    for size in SIZES:
        with tempfile.TemporaryDirectory() as folder:
            row = profile(ct, Path(folder), size, gate, down)
        result['runs'].append(row)
        print(size, {k:round(v['median_ms'],4) for k,v in row['latency'].items()}, flush=True)
    result['parity_passed'] = all(item['passed'] for row in result['runs'] for item in row['parity'].values())
    with path.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    if not result['parity_passed']:
        raise SystemExit('Numerical parity failed. Retain results for diagnostics only.')


if __name__ == '__main__':
    main()
