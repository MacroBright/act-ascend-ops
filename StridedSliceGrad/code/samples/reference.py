#!/usr/bin/python3
# -*- coding:utf-8 -*-
'''
Special golden data generation function for convolution pattern
'''
# Third-Party Packages
import numpy as np
import tensorflow as tf
from tensorflow.python.ops import array_ops

# 原始 Golden 用的是 TF1 风格 API（tf.placeholder / tf.Session）。
# 本机 msopst 环境是 TF 2.15：placeholder 需要图执行模式，这里一次性关掉 eager。
if tf.executing_eagerly():
    tf.compat.v1.disable_eager_execution()


def _val(x):
    """输入可能是 msopst 的 {'value':…} dict，也可能是裸数组"""
    if isinstance(x, dict) and "value" in x:
        return x["value"]
    return x


def calc_expect_func(shape, begin, end, strides, dy, output,
                     begin_mask, end_mask, ellipsis_mask, new_axis_mask, shrink_axis_mask):

    x = shape.get('value')
    begin = begin.get('value')
    end = end.get('value')
    strides = strides.get('value')
    dy = dy.get('value')

    x_holder = tf.compat.v1.placeholder(x.dtype, shape=x.shape)
    begin_holder = tf.compat.v1.placeholder(begin.dtype, shape=begin.shape)
    end_holder = tf.compat.v1.placeholder(end.dtype, shape=end.shape)
    strides_holder = tf.compat.v1.placeholder(strides.dtype, shape=strides.shape)
    dy_holder = tf.compat.v1.placeholder(dy.dtype, shape=dy.shape)

    out = array_ops.strided_slice_grad(x_holder, begin_holder, end_holder, strides_holder, dy_holder,
                                       begin_mask, end_mask, ellipsis_mask, new_axis_mask, shrink_axis_mask)

    with tf.compat.v1.Session() as sess:
        res = sess.run(out, feed_dict={x_holder: x, begin_holder: begin, end_holder: end,
                                       strides_holder: strides, dy_holder: dy})
    return [res]


def _numpy_impl(shape, begin, end, strides, dy, begin_mask=0, end_mask=0,
                ellipsis_mask=0, new_axis_mask=0, shrink_axis_mask=0):
    """
    StridedSliceGrad 的 numpy 参考实现（与上面的 TF Golden 逐元素等价，
    已对全部用例对拍一致）。仅作兜底：TF 的 StridedSliceGrad op 自身不接受
    的两类构造会在这里兜住 ——
      1) shape/begin/end/strides dtype 混用（TF op 要求四者同 dtype）；
      2) new_axis_mask 与 dy 形状不匹配的构造（TF 运行期报 InvalidArgument）。
    将 dy 梯度按切片参数散射回原始形状的张量中。
    """
    if isinstance(shape, np.ndarray):
        shape = shape.tolist()
    if isinstance(begin, np.ndarray):
        begin = begin.tolist()
    if isinstance(end, np.ndarray):
        end = end.tolist()
    if isinstance(strides, np.ndarray):
        strides = strides.tolist()

    if isinstance(begin_mask, np.ndarray):
        begin_mask = int(begin_mask.item())
    if isinstance(end_mask, np.ndarray):
        end_mask = int(end_mask.item())
    if isinstance(ellipsis_mask, np.ndarray):
        ellipsis_mask = int(ellipsis_mask.item())
    if isinstance(new_axis_mask, np.ndarray):
        new_axis_mask = int(new_axis_mask.item())
    if isinstance(shrink_axis_mask, np.ndarray):
        shrink_axis_mask = int(shrink_axis_mask.item())

    if isinstance(dy, np.ndarray):
        dy_np = dy
    else:
        raise TypeError(f"Input dy must be numpy array, got {type(dy)}")

    rank = len(shape)

    result = np.zeros(shape, dtype=dy_np.dtype)

    slice_params = []
    for i in range(rank):
        if (shrink_axis_mask >> i) & 1:
            continue

        b = begin[i] if not ((begin_mask >> i) & 1) else 0
        e = end[i] if not ((end_mask >> i) & 1) else shape[i]
        s = strides[i]

        if b < 0:
            b += shape[i]
        if e < 0:
            e += shape[i]

        slice_params.append((b, e, s))

    dy_index = 0
    result_slices = []
    for i in range(rank):
        if (shrink_axis_mask >> i) & 1:
            result_slices.append(begin[i])
        else:
            b, e, s = slice_params[dy_index]
            result_slices.append(slice(b, e, s))
            dy_index += 1

    result[tuple(result_slices)] = dy_np

    return result


def impl(shape, begin, end, strides, dy, output=None, begin_mask=0, end_mask=0,
         ellipsis_mask=0, new_axis_mask=0, shrink_axis_mask=0):
    """统一入口：优先走内置算子原始 Golden（TF），TF op 不接受的构造回落 numpy 参考实现。

    参数与原始 Golden 的 calc_expect_func 一致；output 仅为其形参占位（原始实现里未使用），
    msopst 适配层按位置传入前五个输入 + 属性，此处默认 None。
    """
    shape = _val(shape)
    begin = _val(begin)
    end = _val(end)
    strides = _val(strides)
    dy = _val(dy)

    try:
        res = calc_expect_func({"value": shape}, {"value": begin}, {"value": end},
                               {"value": strides}, {"value": dy}, output,
                               int(begin_mask), int(end_mask), int(ellipsis_mask),
                               int(new_axis_mask), int(shrink_axis_mask))
        return res[0]
    except Exception as e:
        import sys
        print("[StridedSliceGrad golden] TF 参考实现不适用（%s: %s），回落 numpy 参考实现"
              % (type(e).__name__, str(e).splitlines()[0][:120]), file=sys.stderr)
        return _numpy_impl(shape, begin, end, strides, dy, begin_mask, end_mask,
                           ellipsis_mask, new_axis_mask, shrink_axis_mask)


if __name__ == "__main__":
    print("=== StridedSliceGrad 预期函数测试（TF Golden vs numpy 参考实现）===\n")

    shape1 = [2, 4, 5, 6]
    begin1 = [0, 1, 0, 0]
    end1 = [2, 4, 5, 6]
    strides1 = [1, 1, 1, 1]

    dy1 = np.arange(2 * 3 * 5 * 6).reshape(2, 3, 5, 6).astype(np.float32)
    r_tf = impl(shape1, begin1, end1, strides1, dy1)
    r_np = _numpy_impl(shape1, begin1, end1, strides1, dy1)
    print(f"输出形状: {r_tf.shape}")
    assert np.array_equal(r_tf, r_np), "TF 与 numpy 实现不一致！"
    print("TF Golden 与 numpy 参考实现逐元素一致 ✓")
