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


"""Paged GPU storage for the process-wide SU(2) tensor cache.

`lookup` groups hits by device and evaluates missing rows. The pages track
keys and offsets into a shared device buffer. The array kernels gather and
insert payloads at those offsets and can also be inspected by the GPU diagnostics.
"""

from .kernels import _encode as _encode
from .kernels import _fill as _fill
from .kernels import _gather as _gather
from .kernels import _insert as _insert
from .kernels import _merge_remote as _merge_remote
from .kernels import _select as _select
from .lookup import _lookup as _lookup
from .lookup import _place as _place
from .lookup import _store_rows as _store_rows
from .lookup import cache as cache
from .lookup import cached_map_device as cached_map_device
from .pages import _Arena as _Arena
from .pages import _Page as _Page
from .pages import _page_ids as _page_ids
from .pages import _words as _words
