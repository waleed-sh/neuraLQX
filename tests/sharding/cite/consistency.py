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


"""Check that ranks with independent hash seeds produce byte-identical BibTeX."""


def check_rank_citations():
    import hashlib

    import numpy as np
    from jax.experimental.multihost_utils import process_allgather

    import jax
    import neuralqx as nqx

    citation = (
        nqx.cite.netket.flax.jax
        if jax.process_index() == 0
        else nqx.cite.jax.flax.netket
    )
    digest = np.frombuffer(
        hashlib.sha256(str(citation).encode("utf-8")).digest(), np.uint8
    )
    ranks = np.asarray(process_allgather(digest))
    assert ranks.shape == (jax.process_count(), 32)
    np.testing.assert_array_equal(ranks, np.broadcast_to(digest, ranks.shape))


if __name__ == "__main__":
    from tests.sharding.cluster import run_worker

    run_worker(check_rank_citations)
