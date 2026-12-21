"""Fixed-order sums on the GPU: the order of ``numpy.add.at``, bit for bit (D41 a).

cupy's ``add.at`` and weighted ``bincount`` resolve colliding writes with atomic adds, so the order
in which one destination's contributions land changes from run to run. That never moved an integer
sum (fp64 adds integers below 2**53 exactly in any order), but the ``cell_mean`` pseudobulk sums
fractions, whose last digits depend on the order: its first GPU gate failed two partial-vs-whole
tests by ~1 ULP.

Here each destination gets ONE thread, which adds that destination's contributions one at a time in
input order, starting from the destination's current value -- ``numpy.add.at``'s semantics. So:

* a run repeats bit for bit;
* how the cells are split into blocks does not matter: a destination's running sum is carried
  through the persistent accumulator in global row order, block after block;
* a GPU sum equals the CPU's whenever the values added are equal (numpy adds in the same order).

The cost is one stable sort of the flat index per call, shared by every destination of that call,
and a sequential loop per destination, whose length is bounded by the cells of one group in one
block.
"""

from __future__ import annotations

import functools

import numpy as np

_THREADS = 256

# `acc = acc + v` is a plain IEEE add: no multiply for a contraction to fuse, and NVRTC never
# reassociates floating-point adds. fp64 keeps subnormals (flush-to-zero applies to fp32 only).
_SOURCE = r"""
extern "C" __global__
void cev2_ordered_segment_add(const long long* __restrict__ keys,
                              const double* __restrict__ vals,
                              const long long* __restrict__ starts,
                              const long long n_segments,
                              const long long n,
                              double* __restrict__ dst)
{
    const long long s = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_segments) return;
    const long long begin = starts[s];
    const long long end = (s + 1 < n_segments) ? starts[s + 1] : n;
    const long long k = keys[begin];
    double acc = dst[k];
    for (long long j = begin; j < end; ++j) {
        acc = acc + vals[j];
    }
    dst[k] = acc;
}

extern "C" __global__
void cev2_csr_row_sums(const double* __restrict__ data,
                       const long long* __restrict__ indptr,
                       const long long n_rows,
                       double* __restrict__ out)
{
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows) return;
    double acc = 0.0;
    for (long long j = indptr[r]; j < indptr[r + 1]; ++j) {
        acc = acc + data[j];
    }
    out[r] = acc;
}
"""


@functools.lru_cache(maxsize=None)
def _module():
    import cupy as cp

    return cp.RawModule(code=_SOURCE)


def _grid(n):
    return ((n + _THREADS - 1) // _THREADS,)


def _check_range(index, size):
    if index.size and (int(index.min()) < 0 or int(index.max()) >= size):
        raise IndexError(f"ordered_add_at: an index falls outside an axis of size {size}")


def ordered_add_at(idx, *pairs):
    """``dst[idx] += val`` for each ``(dst, val)`` in ``pairs``, every destination taking its
    contributions one at a time in input order -- ``numpy.add.at``'s semantics, on numpy or cupy.

    ``idx`` indexes every ``dst`` alike: an integer array for 1-D destinations, a ``(rows, cols)``
    pair for 2-D ones; each ``val`` has one entry per index. numpy destinations go to
    ``np.add.at`` (the CPU path, unchanged). cupy destinations must be float64 and C-contiguous,
    and an index outside a destination -- a negative one included -- raises ``IndexError`` there
    instead of writing out of bounds (numpy's ``add.at`` wraps a negative index).
    """
    if not pairs:
        return
    if isinstance(pairs[0][0], np.ndarray):
        for dst, val in pairs:
            np.add.at(dst, idx, val)
        return
    _cupy_ordered_add_at(idx, pairs)


def _cupy_ordered_add_at(idx, pairs):
    import cupy as cp

    shape = pairs[0][0].shape
    for dst, _ in pairs:
        if (not isinstance(dst, cp.ndarray) or dst.dtype != cp.float64
                or not dst.flags.c_contiguous or dst.shape != shape):
            raise TypeError("ordered_add_at: every destination must be a C-contiguous float64 "
                            "cupy array, all of one shape")
    if isinstance(idx, tuple):
        if len(idx) != 2 or len(shape) != 2:
            raise ValueError("ordered_add_at: a (rows, cols) index needs 2-D destinations")
        rows = cp.asarray(idx[0]).astype(cp.int64, copy=False).ravel()
        cols = cp.asarray(idx[1]).astype(cp.int64, copy=False).ravel()
        if rows.size != cols.size:
            raise ValueError("ordered_add_at: rows and cols differ in length")
        _check_range(rows, shape[0])
        _check_range(cols, shape[1])
        flat = rows * shape[1] + cols
    else:
        if len(shape) != 1:
            raise ValueError("ordered_add_at: a 1-D index needs 1-D destinations")
        flat = cp.asarray(idx).astype(cp.int64, copy=False).ravel()
        _check_range(flat, shape[0])
    n = int(flat.size)
    if any(int(val.size) != n for _, val in pairs):
        raise ValueError("ordered_add_at: every value array needs one entry per index")
    if n == 0:
        return
    # Stable (cupy documents argsort as stable): equal keys keep their input order, which is
    # the order each destination's thread then adds them in.
    order = cp.argsort(flat)
    keys = flat[order]
    head = cp.empty(n, dtype=cp.bool_)
    head[0] = True
    cp.not_equal(keys[1:], keys[:-1], out=head[1:])
    starts = cp.flatnonzero(head)
    n_seg = int(starts.size)
    kernel = _module().get_function("cev2_ordered_segment_add")
    for dst, val in pairs:
        vals = cp.asarray(val, dtype=cp.float64).ravel()[order]
        kernel(_grid(n_seg), (_THREADS,), (keys, vals, starts, np.int64(n_seg), np.int64(n), dst))


def cupy_row_sums(data, indptr):
    """``[n_rows]`` float64: each CSR row's stored values added in stored order from 0.0.

    The order of the CPU device's weighted ``bincount``, one thread per row; cupy's own weighted
    ``bincount`` adds a row's values by atomics, so a fractional row's total varied in its last
    digits from run to run (D41 a).
    """
    import cupy as cp

    data = cp.ascontiguousarray(data, dtype=cp.float64)
    indptr = cp.ascontiguousarray(indptr, dtype=cp.int64)
    n_rows = max(int(indptr.size) - 1, 0)
    out = cp.empty(n_rows, dtype=cp.float64)
    if n_rows:
        _module().get_function("cev2_csr_row_sums")(
            _grid(n_rows), (_THREADS,), (data, indptr, np.int64(n_rows), out))
    return out
