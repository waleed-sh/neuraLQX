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

"""Resolve notebook documentation links and expose saved source downloads."""

import logging
import posixpath
from pathlib import PurePosixPath
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from bs4 import BeautifulSoup
from mkdocs.utils import get_relative_url


log = logging.getLogger("mkdocs.hooks.notebooks")


def on_page_content(html, *, page, files, **kwargs):
    if not page.file.src_uri.endswith(".ipynb"):
        return html

    # nbconvert bypasses MkDocs' Markdown link resolver. Keep source-relative
    # links in the downloadable notebook and resolve them only for the site.
    document = BeautifulSoup(html, "html.parser")
    source_directory = posixpath.dirname(page.file.src_uri)
    for anchor in document.find_all("a", href=True):
        href = anchor["href"]
        parts = urlsplit(href)
        if parts.scheme or parts.netloc or parts.path.startswith("/"):
            continue
        if not parts.path.endswith((".md", ".ipynb")):
            continue
        source_uri = posixpath.normpath(
            posixpath.join(source_directory, unquote(parts.path))
        )
        target = files.get_file_from_path(source_uri)
        if target is None:
            log.warning(
                "Notebook '%s' links to missing documentation page '%s'.",
                page.file.src_uri,
                href,
            )
            continue
        destination = get_relative_url(target.url, page.url)
        anchor["href"] = urlunsplit(("", "", destination, parts.query, parts.fragment))

    filename = quote(PurePosixPath(page.file.src_uri).name)
    download = f'<p class="nqx-notebook-download"><a href="{filename}" download>Download notebook</a></p>'
    return f"{download}\n{document}"
