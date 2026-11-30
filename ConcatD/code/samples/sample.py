import argparse
from pathlib import Path

import numpy as np
import ml_dtypes
import reference


ROOT = Path(__file__).resolve().parent
BF16 = ml_dtypes.bfloat16

# 多测试点：覆盖 d=0/d>0/负轴、K=1/3/4、1/2/4/8 字节 dtype、零尺寸维、rank 1~4、大张量
# 注意：必须与 examples/test_aclnn_concat_d.cpp 的 Cases() 逐项一致
CASES = [
    dict(name="d0_1d_fp32", inputs=[([3], "float32"), ([5], "float32")], dim=0,
         out=([8], "float32")),
    dict(name="d1_2d_fp32", inputs=[([2, 3], "float32"), ([2, 5], "float32")], dim=1,
         out=([2, 8], "float32")),
    dict(name="d2_3d_fp32", inputs=[([2, 3, 4], "float32"), ([2, 3, 6], "float32")], dim=2,
         out=([2, 3, 10], "float32")),
    dict(name="d1_neg_axis_fp16", inputs=[([4, 2], "float16"), ([4, 6], "float16")], dim=-1,
         out=([4, 8], "float16"), tol=1e-3),
    dict(name="d1_k3_int8", inputs=[([2, 4], "int8"), ([2, 6], "int8"), ([2, 8], "int8")], dim=1,
         out=([2, 18], "int8")),
    dict(name="d1_int64", inputs=[([3, 7], "int64"), ([3, 9], "int64")], dim=1,
         out=([3, 16], "int64")),
    dict(name="d0_large_fp32", inputs=[([4096], "float32"), ([8192], "float32")], dim=0,
         out=([12288], "float32")),
    # ---- 泛化边界 ----
    dict(name="k1_fp32", inputs=[([7], "float32")], dim=0, out=([7], "float32")),
    dict(name="d0_k4_fp32", inputs=[([2], "float32"), ([3], "float32"), ([4], "float32"), ([5], "float32")],
         dim=0, out=([14], "float32")),
    dict(name="d0_empty_axis_fp32", inputs=[([0], "float32"), ([5], "float32")], dim=0,
         out=([5], "float32")),
    dict(name="d1_empty_row_fp32", inputs=[([2, 0], "float32"), ([2, 3], "float32")], dim=1,
         out=([2, 3], "float32")),
    dict(name="d1_zero_outer_fp32", inputs=[([0, 3], "float32"), ([0, 5], "float32")], dim=1,
         out=([0, 8], "float32")),
    dict(name="d3_rank4_fp32", inputs=[([2, 2, 2, 3], "float32"), ([2, 2, 2, 5], "float32")], dim=3,
         out=([2, 2, 2, 8], "float32")),
    # ---- 其余 dtype ----
    dict(name="d1_bf16", inputs=[([2, 3], "bfloat16"), ([2, 5], "bfloat16")], dim=1,
         out=([2, 8], "bfloat16"), tol=1e-3),
    dict(name="d1_int16", inputs=[([2, 3], "int16"), ([2, 5], "int16")], dim=1, out=([2, 8], "int16")),
    dict(name="d1_uint8", inputs=[([2, 3], "uint8"), ([2, 5], "uint8")], dim=1, out=([2, 8], "uint8")),
    dict(name="d1_uint16", inputs=[([2, 3], "uint16"), ([2, 5], "uint16")], dim=1, out=([2, 8], "uint16")),
    dict(name="d1_uint32", inputs=[([2, 3], "uint32"), ([2, 5], "uint32")], dim=1, out=([2, 8], "uint32")),
    dict(name="d1_uint64", inputs=[([2, 3], "uint64"), ([2, 5], "uint64")], dim=1, out=([2, 8], "uint64")),
    dict(name="d1_int32", inputs=[([2, 3], "int32"), ([2, 5], "int32")], dim=1, out=([2, 8], "int32")),
    dict(name="d7_rank8_fp32",
         inputs=[([1, 1, 1, 1, 1, 1, 1, 2], "float32"), ([1, 1, 1, 1, 1, 1, 1, 3], "float32")], dim=7,
         out=([1, 1, 1, 1, 1, 1, 1, 5], "float32")),
    # ---- 大张量稳态带宽测试点 ----
    dict(name="8MB_d0_fp32", inputs=[([1048576], "float32"), ([1048576], "float32")], dim=0,
         out=([2097152], "float32")),
    dict(name="16MB_d1_fp32", inputs=[([1024, 2048], "float32"), ([1024, 2048], "float32")], dim=1,
         out=([1024, 4096], "float32")),
]


def _dtype(dtype):
    return np.dtype(ml_dtypes.bfloat16) if dtype == "bfloat16" else np.dtype(dtype)


def _make_array(rng, shape, dtype):
    np_dtype = _dtype(dtype)
    if np.issubdtype(np_dtype, np.integer):
        low = 0 if np.issubdtype(np_dtype, np.unsignedinteger) else -10
        return rng.integers(low, 10, shape, dtype=np_dtype)
    return rng.uniform(-10, 10, shape).astype(np_dtype)


def _case_dirs(directory, case):
    cdir = directory / case["name"]
    for sub in ("input", "output", "golden"):
        (cdir / sub).mkdir(parents=True, exist_ok=True)
    return cdir


def generate(directory):
    rng = np.random.default_rng(42)
    for case in CASES:
        cdir = _case_dirs(directory, case)
        arrays = []
        for i, (shape, dtype) in enumerate(case["inputs"]):
            arr = _make_array(rng, shape, dtype)
            (cdir / "input" / f"input_values_{i}.bin").write_bytes(arr.tobytes())
            arrays.append(arr)
        result = np.asarray(reference.impl(arrays, case["dim"]))
        out_shape, out_dtype = case["out"]
        if list(result.shape) != list(out_shape) or result.dtype != _dtype(out_dtype):
            raise ValueError(f"reference dtype/shape mismatch: {case['name']}")
        (cdir / "golden" / "output_data.bin").write_bytes(result.tobytes())
    print("Sample data generated.")


def verify(directory):
    passed = True
    for case in CASES:
        name = case["name"]
        cdir = directory / name
        out_shape, out_dtype = case["out"]
        dtype = _dtype(out_dtype)
        expected_bytes = int(np.prod(out_shape, dtype=np.int64)) * dtype.itemsize
        try:
            raw = (cdir / "output" / "output_data.bin").read_bytes()
            golden = (cdir / "golden" / "output_data.bin").read_bytes()
            if len(raw) != expected_bytes or len(golden) != expected_bytes:
                raise ValueError(f"byte size mismatch: {len(raw)}/{len(golden)} != {expected_bytes}")
            a, b = [np.frombuffer(v, dtype=dtype) for v in (raw, golden)]
            if np.issubdtype(dtype, np.integer):
                bad = int(np.count_nonzero(a != b))
            else:
                tol = case.get("tol", 1e-4)
                close = np.isclose(a.astype(np.float64), b.astype(np.float64), rtol=tol, atol=tol,
                                   equal_nan=True)
                bad = int(np.count_nonzero(~close))
            ok = bad == 0
            print(("PASS" if ok else "Wrong Answer") + f": {name}, mismatched={bad}/{a.size}")
            passed &= ok
        except (OSError, ValueError) as error:
            print(f"VERIFY ERROR: {name}: {error}")
            passed = False
    print("PASSED" if passed else "FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("generate", "verify"))
    parser.add_argument("--directory", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    try:
        if args.action == "generate":
            generate(args.directory)
        else:
            raise SystemExit(verify(args.directory))
    except Exception as error:
        print("SAMPLE ERROR: " + str(error))
        raise SystemExit(2)