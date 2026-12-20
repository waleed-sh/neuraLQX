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


"""Validate the release documentation in its dedicated build environment."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

if importlib.util.find_spec("mkdocs") is None:
    raise unittest.SkipTest("Install docs/requirements.txt to check documentation infrastructure")

from bs4 import BeautifulSoup
from mkdocs.config import load_config
from mkdocs.structure.files import Files

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("docs_api", ROOT / "docs/hooks/api.py")
API = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(API)


class InfrastructureTests(unittest.TestCase):
    def test_documentation_dependency_sets_match(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())
        requirements = {
            line.strip()
            for line in (ROOT / "docs/requirements.txt").read_text().splitlines()
            if line.strip() and not line.startswith("#")
        }
        self.assertEqual(requirements, set(project["project"]["optional-dependencies"]["docs"]))
        self.assertEqual(requirements, set(project["dependency-groups"]["docs"]))

    def test_api_discovery_and_rebuild_do_not_import_the_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = {
                "neuralqx/__init__.py": "raise RuntimeError('must never be imported')",
                "neuralqx/graph/__init__.py": "__all__ = ['Graph']",
                "neuralqx/graph/implementation.py": "class Graph: pass",
                "neuralqx/config.py": "__all__: list[str] = ['config']",
                "neuralqx/_private/__init__.py": "",
                "neuralqx/experimental/__init__.py": "",
                "neuralqx/experimental/research/__init__.py": "",
            }
            for path, content in sources.items():
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content)
            (root / "docs").mkdir()
            configuration = root / "mkdocs.yml"
            configuration.write_text(
                "site_name: Test\nplugins: []\nnav:\n"
                "  - API reference:\n"
                "      - Public API:\n"
                "          - Overview: api/public/index.md\n"
                "      - Experimental API:\n"
                "          - Overview: api/experimental/index.md\n"
                f"hooks: [{json.dumps(str(ROOT / 'docs/hooks/api.py'))}]\n"
            )
            config = load_config(str(configuration))
            files = config.plugins.on_files(Files([]), config=config)
            self.assertEqual(len(files), 5)
            self.assertIsNotNone(files.get_file_from_path("api/public/neuralqx/graph/index.md"))
            self.assertIsNotNone(
                files.get_file_from_path("api/experimental/neuralqx/experimental/research/index.md")
            )
            self.assertFalse(any("_private" in file.src_uri for file in files))
            self.assertFalse(any("implementation" in file.src_uri for file in files))
            first_navigation = json.dumps(config.nav)
            config.plugins.on_files(Files([]), config=config)
            self.assertEqual(first_navigation, json.dumps(config.nav))
            self.assertEqual(list((root / "docs").iterdir()), [])

    def test_namespace_navigation_preserves_deep_children(self):
        nav = API.namespace_nav(
            {
                "neuralqx": "root.md",
                "neuralqx.graph": "graph.md",
                "neuralqx.graph.utils": "utils.md",
            },
            "neuralqx",
        )
        self.assertEqual(
            nav,
            [{"neuralqx": "root.md"}, {"graph": [{"Overview": "graph.md"}, {"utils": "utils.md"}]}],
        )

    def test_saved_notebook_outputs_render_without_execution(self):
        # Use the actual notebook settings, including execute:false and caching.
        config = load_config(str(ROOT / "mkdocs.yml"))
        notebook_options = dict(config.plugins["mkdocs-jupyter"].config)
        self.assertIs(notebook_options["execute"], False)
        self.assertIs(notebook_options["include_requirejs"], False)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            docs = root / "docs"
            docs.mkdir()
            (docs / "index.md").write_text("# Overview\n")
            notebook_options["cache_dir"] = str(root / "cache")
            fixture = {
                "site_name": "Notebook check",
                "theme": {
                    "name": "shadcn",
                    "custom_dir": str(ROOT / "docs/overrides"),
                    "show_stargazers": False,
                },
                "plugins": [{"mkdocs-jupyter": notebook_options}],
                "hooks": [str(ROOT / "docs/hooks/notebooks.py")],
                "nav": [
                    {"Start here": [{"Overview": "index.md"}]},
                    {"Tutorials": [{"Graphs": [{"Advanced": [{"Saved output": "saved.ipynb"}]}]}]},
                ],
            }
            # JSON is valid YAML and keeps paths portable across operating systems.
            (root / "mkdocs.yml").write_text(json.dumps(fixture))
            notebook = {
                "cells": [
                    {
                        "cell_type": "markdown",
                        "id": "title",
                        "metadata": {},
                        "source": [
                            "# Saved output\n\n"
                            "[Read the overview](index.md?view=tutorial#overview)\n\n"
                            "[This notebook](saved.ipynb#saved-output)\n\n"
                            "[External reference](https://example.org/guide.md)\n\n"
                            "[This heading](#saved-output)"
                        ],
                    },
                    {
                        "cell_type": "code",
                        "id": "no-execution",
                        "metadata": {},
                        "execution_count": 1,
                        "source": [
                            "raise RuntimeError('Documentation builds must never execute notebooks')"
                        ],
                        "outputs": [
                            {"output_type": "stream", "name": "stdout", "text": ["Saved result 1"]}
                        ],
                    },
                ],
                "metadata": {
                    "kernelspec": {
                        "name": "deliberately-unavailable-kernel",
                        "display_name": "Must never start",
                        "language": "python",
                    },
                    "language_info": {"name": "python"},
                },
                "nbformat": 4,
                "nbformat_minor": 5,
            }
            for result in ("Saved result 1", "Saved result 2"):
                notebook["cells"][1]["outputs"][0]["text"] = [result]
                source = json.dumps(notebook)
                (docs / "saved.ipynb").write_text(source)
                build = subprocess.run(
                    [sys.executable, "-m", "mkdocs", "build", "--strict"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=90,
                    check=False,
                )
                self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
                html = (root / "site/saved/index.html").read_text()
                self.assertIn(result, html)
                self.assertEqual((docs / "saved.ipynb").read_text(), source)
                download = json.loads((root / "site/saved/saved.ipynb").read_text())
                self.assertEqual(download, notebook)
                # Desktop and mobile must both retain all nested pages and expand
                # the ancestors of the current page, including depth three.
                document = BeautifulSoup(html, "html.parser")
                self.assertFalse(any(
                    "require.min.js" in script.get("src", "")
                    for script in document.find_all("script")
                ))
                self.assertEqual(document.select_one("a[download]")["href"], "saved.ipynb")
                self.assertEqual(
                    document.find("a", string="Read the overview")["href"],
                    "../?view=tutorial#overview",
                )
                self.assertEqual(
                    document.find("a", string="This notebook")["href"],
                    "./#saved-output",
                )
                self.assertEqual(
                    document.find("a", string="External reference")["href"],
                    "https://example.org/guide.md",
                )
                self.assertEqual(
                    document.find("a", string="This heading")["href"], "#saved-output"
                )
                menus = document.select("nav.nqx-navigation")
                self.assertEqual(len(menus), 2)
                for menu in menus:
                    current = menu.select_one('a[aria-current="page"]')
                    self.assertIsNotNone(current)
                    self.assertEqual(current.get_text(strip=True), "Saved output")
                    self.assertEqual(len(menu.select("details[open]")), 2)


if __name__ == "__main__":
    unittest.main()
