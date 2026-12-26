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


"""Check global reductions, restoration layouts, error agreement and writer ownership."""

from tests.sharding.cluster import run_worker


def check():
    import os
    from pathlib import Path

    import numpy as np
    import pytest

    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    from neuralqx.utils.errors import SerializationError
    from neuralqx.utils.frameworks.transfer import transfer_parameter_tree
    from neuralqx.utils.io.logging import RuntimeLogger
    from neuralqx.utils.io.serialization import CheckpointError
    from neuralqx.utils.io.serialization import load_pytree
    from neuralqx.utils.io.serialization import load_subtree
    from neuralqx.utils.io.serialization import save_pytree
    from neuralqx.utils.io.serialization.registry import encode_config
    from neuralqx.utils.io.serialization.variational import _local_sampler_key
    from neuralqx.utils.io.serialization.variational import _sampler_keys
    from neuralqx.utils.struct import io
    from neuralqx.utils.struct._internals.io import _collective_call
    from tests.sharding.layouts import process_boundary_mesh
    from tests.sharding.layouts import work_mesh
    from tests.sharding.nn.expectations import MODE_IDS
    from tests.sharding.nn.expectations import MODES
    from tests.sharding.nn.expectations import mode_context
    from tests.sharding.utils.checkpoint import check_state_checkpoint
    from tests.sharding.utils.layouts import check_moments

    root = Path(os.environ["NEURALQX_TEST_CLUSTER_DIR"])
    rank = jax.process_index()
    if jax.local_device_count() == 2:
        for mode, name in zip(MODES, MODE_IDS, strict=True):
            with mode_context(mode):
                check_moments(mode)
                check_state_checkpoint(root / name)
        return
    with process_boundary_mesh():
        raw, x = check_moments((True, True, True))
        assert not x.is_fully_addressable
        local = jax.device_put(np.zeros_like(raw), jax.local_devices()[0])
        from_global = transfer_parameter_tree(x, local)
        np.testing.assert_array_equal(from_global, raw)
        assert from_global.sharding.is_equivalent_to(local.sharding, x.ndim)
        from_local = transfer_parameter_tree(
            jax.device_put(raw, jax.local_devices()[0]), x
        )
        for shard in from_local.addressable_shards:
            np.testing.assert_array_equal(shard.data, raw[shard.index])
        with pytest.raises(CheckpointError, match="Sharded data"):
            encode_config(x)
        # Replicated donor buffers can be read locally even when tensor devices interleave hosts.
        replicated = jax.device_put(x, NamedSharding(x.sharding.mesh, P()))
        np.testing.assert_array_equal(transfer_parameter_tree(replicated, local), raw)
        assert encode_config(replicated)["shape"] == list(raw.shape)
        with pytest.raises(SerializationError, match="export"):
            io.to_state_dict(x)
        with pytest.raises(CheckpointError, match="replicated"):
            save_pytree(root / "inconsistent-values", {"energy": np.array([rank])})

        def only_worker_fails():
            if rank:
                raise ArithmeticError("collector failure")

        with pytest.raises(RuntimeError, match="ArithmeticError"):
            _collective_call(only_worker_fails, context="checkpoint inspection")
        seed_bits = np.asarray(jax.random.key_data(jax.random.key(42)))
        shared = jax.make_array_from_callback(
            seed_bits.shape, replicated.sharding, lambda idx: seed_bits[idx]
        )
        shared_roots = _sampler_keys(jax.random.wrap_key_data(shared))
        np.testing.assert_array_equal(
            jax.random.key_data(shared_roots).addressable_shards[0].data,
            np.broadcast_to(seed_bits, (jax.process_count(), seed_bits.size)),
        )
        all_bits = np.broadcast_to(seed_bits, (jax.device_count(), seed_bits.size))
        distributed = jax.make_array_from_callback(
            all_bits.shape,
            NamedSharding(work_mesh(), P("chains", None)),
            lambda idx: all_bits[idx],
        )
        with pytest.raises(
            CheckpointError, match="root key must be local or replicated"
        ):
            _sampler_keys(jax.random.wrap_key_data(distributed))
        for distinct in (False, True):
            root_key = jax.random.key(42 + (rank if distinct else 0))
            combined = _sampler_keys(root_key)
            expected = [
                jax.random.key_data(jax.random.key(42 + (r if distinct else 0)))
                for r in range(2)
            ]
            np.testing.assert_array_equal(
                jax.random.key_data(combined).addressable_shards[0].data,
                np.stack(expected),
            )
            local_key = _local_sampler_key(combined, {"process_sampler_keys": True})
            np.testing.assert_array_equal(
                jax.random.key_data(local_key), jax.random.key_data(root_key)
            )
        check_state_checkpoint(root / "wave")

        for suffix in ("", ".zip"):
            path = root / ("struct" + suffix)
            io.export(
                {
                    "data": x,
                    "local": np.array([rank]),
                    "empty": np.empty((3, 0), dtype=np.float32),
                },
                path,
            )
            restored = io.load(path)
            assert restored["empty"].shape == (3, 0)
            np.testing.assert_array_equal(restored["data"], raw)
            np.testing.assert_array_equal(restored["local"], [0])
            with pytest.raises(FileExistsError):
                io.export({"data": x}, path)
            with pytest.raises(SerializationError, match="disagree"):
                io.export({"rank": rank}, path)
        with pytest.raises(FileNotFoundError):
            io.load(root / "missing")
        dest = root / "global.nqx"
        save_pytree(dest, {"a": x, "b": x * 2})
        target = jax.ShapeDtypeStruct(
            x.shape,
            x.dtype,
            sharding=NamedSharding(work_mesh(), P(None, None, "chains")),
        )
        for value in (
            load_subtree(dest, "a", target),
            load_pytree(dest, {"a": target, "b": target})["a"],
        ):
            assert value.sharding.is_equivalent_to(target.sharding, 3)
            for s in value.addressable_shards:
                np.testing.assert_array_equal(s.data, raw[s.index])
        with pytest.raises(CheckpointError):
            save_pytree(root / "mismatch.nqx", {"a": x}, metadata={"rank": rank})
        for enabled in (False, True):
            log = RuntimeLogger(log_on_all_processes=enabled)
            log(0, {"mean": x.mean()})
            assert bool(log.data) == (rank == 0 or enabled)
            out = log.save_json(root / f"rank-{rank}-{enabled}.json")
            assert out.exists() == (rank == 0 or enabled)


if __name__ == "__main__":
    run_worker(check)
