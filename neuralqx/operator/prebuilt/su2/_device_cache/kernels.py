# Copyright (c) 2026 The neuraLQX Authors - All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Gather, encode and insert tensor rows in word-addressed device storage."""

from functools import partial

import jax.numpy as jnp
import numpy as np

import jax

from .pages import _words


def _select(array, indices, columns):
    value = array[indices]
    if columns is not None:
        value = jnp.take_along_axis(
            value, columns.reshape((len(indices), *((1,) * (value.ndim - 1)))), axis=-1
        )[..., 0]
    return value


@partial(jax.jit, static_argnames=("spec",))
def _gather(data, offsets, columns, *, spec):
    packed = jax.lax.gather(
        data,
        offsets[:, None],
        jax.lax.GatherDimensionNumbers(
            offset_dims=(1,), collapsed_slice_dims=(), start_index_map=(0,)
        ),
        slice_sizes=(_words(spec),),
        mode="fill",
        fill_value=0,
    )
    outputs, start = [], 0
    for shape, dtype in spec:
        size = int(np.prod(shape)) * dtype.itemsize
        words = (size + 3) // 4
        raw = packed[:, start : start + words].view(jnp.uint8)[:, :size]
        if np.issubdtype(dtype, np.complexfloating):
            parts = raw.view(np.finfo(dtype).dtype)
            value = jax.lax.complex(parts[:, 0::2], parts[:, 1::2])
        else:
            value = raw.view(dtype)
        value = value.reshape((len(offsets), *shape))
        if columns is not None:
            value = jnp.take_along_axis(
                value,
                columns.reshape((len(offsets), *((1,) * (value.ndim - 1)))),
                axis=-1,
            )[..., 0]
        outputs.append(value)
        start += words
    return tuple(outputs)


@partial(jax.jit, donate_argnums=(0,))
def _fill(outputs, values, positions, indices, columns):
    return tuple(
        out.at[positions].set(_select(value, indices, columns), mode="drop")
        for out, value in zip(outputs, values, strict=True)
    )


@partial(jax.jit, donate_argnums=(0,))
def _merge_remote(outputs, values, indices, columns):
    active = indices >= 0
    return tuple(
        jnp.where(
            active.reshape((len(active), *((1,) * (out.ndim - 1)))),
            _select(value, jnp.maximum(indices, 0), columns),
            out,
        )
        for out, value in zip(outputs, values, strict=True)
    )


@partial(jax.jit, donate_argnums=(0,))
def _insert(data, offsets, values, indices):
    # Each update is a contiguous row, not one scatter index per stored word.
    return jax.lax.scatter(
        data,
        offsets[:, None],
        values[indices],
        jax.lax.ScatterDimensionNumbers(
            update_window_dims=(1,),
            inserted_window_dims=(),
            scatter_dims_to_operand_dims=(0,),
        ),
        mode="drop",
    )


@jax.jit
def _encode(leaves):
    finite = jnp.ones(len(leaves[0]), bool)
    packed = []
    for leaf in leaves:
        flat = leaf.reshape((len(leaf), int(np.prod(leaf.shape[1:]))))
        finite &= jnp.all(jnp.isfinite(flat), axis=1)
        if np.issubdtype(flat.dtype, np.complexfloating):
            flat = jnp.stack((flat.real, flat.imag), axis=-1).reshape((len(leaf), -1))
        raw = flat.view(jnp.uint8)
        raw = jnp.pad(raw, ((0, 0), (0, -raw.shape[1] % 4)))
        packed.append(raw.view(jnp.uint32))
    data = jnp.concatenate(packed, axis=1)
    # Bitwise storage preserves dtype, complex components and signed zeros.
    return data, jnp.stack((finite, jnp.all(data == 0, axis=1)), axis=1)
