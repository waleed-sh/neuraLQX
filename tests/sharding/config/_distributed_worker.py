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


"""Initialize the actual distributed runtime through its public configuration."""

import os
import sys

from tests.sharding.cluster import configure_cpu_collectives


def main():
    address, rank, size = sys.argv[1:]
    os.environ.update(
        NEURALQX_DISTRIBUTED="true",
        NEURALQX_DISTRIBUTED_AUTO_INITIALIZE="true",
        NEURALQX_DISTRIBUTED_COORDINATOR_ADDRESS=address,
        NEURALQX_DISTRIBUTED_NUM_PROCESSES=size,
        NEURALQX_DISTRIBUTED_PROCESS_ID=rank,
        NEURALQX_DISTRIBUTED_LOCAL_DEVICE_IDS="0,1",
        NEURALQX_DISTRIBUTED_INITIALIZATION_TIMEOUT="40",
        NEURALQX_SHARDING="samples,operators,tensor",
        NEURALQX_PROFILE_RUN_ID="configuration-integration",
        NEURALQX_PROFILE_TRANSPORT="offline",
    )
    configure_cpu_collectives()
    import numpy as np
    from jax.experimental.multihost_utils import process_allgather

    import jax
    from neuralqx.config import config
    from neuralqx.profile.options import ProfileOptions

    try:
        assert jax.distributed.is_initialized()
        assert (jax.process_index(), jax.process_count(), jax.local_device_count()) == (
            int(rank),
            int(size),
            2,
        )
        assert config.distributed_local_device_ids == (0, 1)
        assert (
            config.sample_sharding_enabled
            and config.operator_sharding_enabled
            and config.network_sharding_enabled
        )
        assert config.distributed_process_id == int(rank)
        opts = ProfileOptions.from_config()
        assert (
            opts.run_id == "configuration-integration" and opts.transport == "offline"
        )
        np.testing.assert_array_equal(
            process_allgather(np.array(int(rank) ** 2 + 5)), [5, 6]
        )
    finally:
        jax.distributed.shutdown()


if __name__ == "__main__":
    main()
