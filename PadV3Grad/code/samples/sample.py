import argparse
from pathlib import Path

import numpy as np
import reference

try:
    import ml_dtypes
    HAS_ML_DTYPES = True
except ImportError:
    ml_dtypes = None
    HAS_ML_DTYPES = False


ROOT = Path(__file__).resolve().parent

# 18-Case 代理压测矩阵（Small 0~5 / Medium 6~11 / Large 12~17）
# 注意：必须与 examples/test_aclnn_pad_v3_grad.cpp 的 Cases() 逐项一致
CASES = [
    # ---- Small (0~5) ----
    dict(
        name="s0_case0_reflect_4d_fp32",
        x_shape=[1, 1, 8, 8],
        x_dtype="float32",
        pad=[[0, 0], [0, 0], [2, 2], [2, 2]],
        pad_shape=[4, 2],
        pad_dtype="int32",
        mode="reflect",
        contig=True,
        y_shape=[1, 1, 4, 4],
    ),
    dict(
        name="s1_reflect_2d_fp16",
        x_shape=[1, 64],
        x_dtype="float16",
        pad=[[0, 0], [4, 4]],
        pad_shape=[2, 2],
        pad_dtype="int32",
        mode="reflect",
        contig=True,
        y_shape=[1, 56],
    ),
    dict(
        name="s2_zeropad_3d_bf16",
        x_shape=[2, 4, 8],
        x_dtype="bfloat16",
        pad=[[0, 0], [0, 0], [0, 0]],
        pad_shape=[3, 2],
        pad_dtype="int64",
        mode="reflect",
        contig=True,
        y_shape=[2, 4, 8],
    ),
    dict(
        name="s3_const_3d_fp32",
        x_shape=[4, 8, 8],
        x_dtype="float32",
        pad=[[1, 1], [2, 2], [2, 2]],
        pad_shape=[3, 2],
        pad_dtype="int32",
        mode="constant",
        contig=True,
        y_shape=[2, 4, 4],
    ),
    dict(
        name="s4_edge_contig_3d_fp16",
        x_shape=[4, 16, 16],
        x_dtype="float16",
        pad=[[1, 1], [2, 2], [0, 0]],
        pad_shape=[3, 2],
        pad_dtype="int32",
        mode="edge",
        contig=True,
        y_shape=[2, 12, 16],
    ),
    dict(
        name="s5_reflect_n1_2d_fp32",
        x_shape=[2, 7],
        x_dtype="float32",
        pad=[[0, 0], [3, 3]],
        pad_shape=[2, 2],
        pad_dtype="int32",
        mode="reflect",
        contig=True,
        y_shape=[2, 1],
    ),
    # ---- Medium (6~11) ----
    dict(
        name="m6_reflect_3d_fp32",
        x_shape=[32, 128, 128],
        x_dtype="float32",
        pad=[[0, 0], [4, 4], [4, 4]],
        pad_shape=[3, 2],
        pad_dtype="int32",
        mode="reflect",
        contig=True,
        y_shape=[32, 120, 120],
    ),
    dict(
        name="m7_sym_noncontig_fp16",
        x_shape=[16, 64, 256],
        x_dtype="float16",
        pad=[1, 2, 4, 1, 2, 4],
        pad_shape=[6],
        pad_dtype="int64",
        mode="symmetric",
        contig=False,
        y_shape=[14, 60, 248],
    ),
    dict(
        name="m8_circ_3d_bf16",
        x_shape=[64, 64, 64],
        x_dtype="bfloat16",
        pad=[[2, 2], [2, 2], [2, 2]],
        pad_shape=[3, 2],
        pad_dtype="int32",
        mode="circular",
        contig=True,
        y_shape=[60, 60, 60],
    ),
    dict(
        name="m9_edge_unalign_fp16",
        x_shape=[512, 33],
        x_dtype="float16",
        pad=[[1, 1], [4, 4]],
        pad_shape=[2, 2],
        pad_dtype="int32",
        mode="edge",
        contig=True,
        y_shape=[510, 25],
    ),
    dict(
        name="m10_reflect_narrow_fp32",
        x_shape=[1024, 15],
        x_dtype="float32",
        pad=[[2, 2], [3, 3]],
        pad_shape=[2, 2],
        pad_dtype="int32",
        mode="reflect",
        contig=True,
        y_shape=[1020, 9],
    ),
    dict(
        name="m11_reflect_contig_fp16",
        x_shape=[128, 256, 64],
        x_dtype="float16",
        pad=[[4, 4], [8, 8], [0, 0]],
        pad_shape=[3, 2],
        pad_dtype="int32",
        mode="reflect",
        contig=True,
        y_shape=[120, 240, 64],
    ),
    # ---- Large (12~17) ----
    dict(
        name="l12_reflect_large_fp32",
        x_shape=[64, 128, 1024],
        x_dtype="float32",
        pad=[[2, 2], [4, 4], [12, 12]],
        pad_shape=[3, 2],
        pad_dtype="int32",
        mode="reflect",
        contig=True,
        y_shape=[60, 120, 1000],
    ),
    dict(
        name="l13_edge_wide_fp16",
        x_shape=[32, 256, 2048],
        x_dtype="float16",
        pad=[[0, 0], [0, 0], [24, 24]],
        pad_shape=[3, 2],
        pad_dtype="int32",
        mode="edge",
        contig=True,
        y_shape=[32, 256, 2000],
    ),
    dict(
        name="l14_const_large_fp16",
        x_shape=[64, 256, 1024],
        x_dtype="float16",
        pad=[[2, 2], [8, 8], [12, 12]],
        pad_shape=[3, 2],
        pad_dtype="int32",
        mode="constant",
        contig=True,
        y_shape=[60, 240, 1000],
    ),
    dict(
        name="l15_zeropad_large_bf16",
        x_shape=[64, 256, 1024],
        x_dtype="bfloat16",
        pad=[[0, 0], [0, 0], [0, 0]],
        pad_shape=[3, 2],
        pad_dtype="int32",
        mode="reflect",
        contig=True,
        y_shape=[64, 256, 1024],
    ),
    dict(
        name="l16_huge_lastdim_fp32",
        x_shape=[8, 32, 32768],
        x_dtype="float32",
        pad=[[0, 0], [2, 2], [384, 384]],
        pad_shape=[3, 2],
        pad_dtype="int32",
        mode="reflect",
        contig=True,
        y_shape=[8, 28, 32000],
    ),
    dict(
        name="l17_circ_multiperiod_fp32",
        x_shape=[4, 16, 64],
        x_dtype="float32",
        pad=[[0, 0], [0, 0], [26, 26]],
        pad_shape=[3, 2],
        pad_dtype="int64",
        mode="circular",
        contig=True,
        y_shape=[4, 16, 12],
    ),
]


def _fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    rounding_bias = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def _bf16_u16_to_fp32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def _dtype(dtype_name: str) -> np.dtype:
    if dtype_name == "bfloat16":
        if HAS_ML_DTYPES:
            return np.dtype(ml_dtypes.bfloat16)
        return np.dtype(np.uint16)
    return np.dtype(dtype_name)


def _tol(dtype_name: str) -> tuple[float, float, float]:
    if dtype_name == "float32":
        return 1e-4, 1e-4, 1e-4
    if dtype_name == "float16":
        return 1e-3, 1e-3, 1e-3
    if dtype_name == "bfloat16":
        return 1e-2, 1e-2, 1e-3
    return 1e-4, 1e-4, 1e-4


def _case_dirs(directory: Path, case: dict) -> Path:
    cdir = directory / case["name"]
    for sub in ("input", "output", "golden"):
        (cdir / sub).mkdir(parents=True, exist_ok=True)
    return cdir


def generate(directory: Path) -> None:
    rng = np.random.default_rng(42)
    for case in CASES:
        cdir = _case_dirs(directory, case)
        (cdir / "output" / "y.bin").unlink(missing_ok=True)
        (cdir / "golden" / "y.bin").unlink(missing_ok=True)

        x_dtype = case["x_dtype"]
        x_shape = case["x_shape"]
        x_fp32 = rng.uniform(-1, 1, x_shape).astype(np.float32)

        if x_dtype == "bfloat16" and not HAS_ML_DTYPES:
            x_u16 = _fp32_to_bf16_u16(x_fp32)
            (cdir / "input" / "x.bin").write_bytes(x_u16.tobytes())
            x_for_ref = _bf16_u16_to_fp32(x_u16)
        else:
            x_arr = x_fp32.astype(_dtype(x_dtype))
            (cdir / "input" / "x.bin").write_bytes(x_arr.tobytes())
            x_for_ref = x_arr

        pad_arr = np.asarray(case["pad"], dtype=np.dtype(case["pad_dtype"])).reshape(case["pad_shape"])
        (cdir / "input" / "paddings.bin").write_bytes(pad_arr.tobytes())

        result = reference.impl(
            x_for_ref,
            pad_arr,
            mode=case["mode"],
            paddings_contiguous=case["contig"],
        )
        result = np.asarray(result)
        if list(result.shape) != list(case["y_shape"]):
            raise ValueError(f"reference shape mismatch: {case['name']} {list(result.shape)} != {case['y_shape']}")

        if x_dtype == "bfloat16" and not HAS_ML_DTYPES:
            out_arr = _fp32_to_bf16_u16(result)
        else:
            out_arr = result.astype(_dtype(x_dtype))
            if out_arr.dtype != _dtype(x_dtype):
                raise ValueError(f"reference dtype mismatch: {case['name']} {out_arr.dtype}")

        (cdir / "golden" / "y.bin").write_bytes(out_arr.tobytes())
    print(f"Sample data generated ({len(CASES)} cases).")


def verify(directory: Path) -> int:
    passed = True
    for case in CASES:
        name = case["name"]
        cdir = directory / name
        x_dtype = case["x_dtype"]
        dtype = _dtype(x_dtype)
        elem_bytes = 2 if x_dtype == "bfloat16" else dtype.itemsize
        expected_bytes = int(np.prod(case["y_shape"], dtype=np.int64)) * elem_bytes
        rtol, atol, tol = _tol(x_dtype)
        try:
            raw = (cdir / "output" / "y.bin").read_bytes()
            golden = (cdir / "golden" / "y.bin").read_bytes()
            if len(raw) != expected_bytes or len(golden) != expected_bytes:
                raise ValueError(f"byte size mismatch: {len(raw)}/{len(golden)} != {expected_bytes}")
            if x_dtype == "bfloat16" and not HAS_ML_DTYPES:
                a = _bf16_u16_to_fp32(np.frombuffer(raw, dtype=np.uint16)).astype(np.float64)
                b = _bf16_u16_to_fp32(np.frombuffer(golden, dtype=np.uint16)).astype(np.float64)
            else:
                a = np.frombuffer(raw, dtype=dtype).astype(np.float64)
                b = np.frombuffer(golden, dtype=dtype).astype(np.float64)
            close = np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
            bad = int(np.count_nonzero(~close))
            ok = bad <= tol * a.size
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
    parser.add_argument("--directory", type=Path, default=ROOT / "build-npu")
    args = parser.parse_args()
    try:
        if args.action == "generate":
            generate(args.directory)
        else:
            raise SystemExit(verify(args.directory))
    except Exception as error:
        print("SAMPLE ERROR: " + str(error))
        raise SystemExit(2)
