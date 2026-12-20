/*
Copyright (c) 2026 The neuraLQX Authors - All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

   http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Notebook Markdown retains dollar delimiters after nbconvert renders it.
// Reuse the theme's KaTeX assets and leave code and rendered equations alone.
document.addEventListener("DOMContentLoaded", () => {
  if (typeof window.renderMathInElement !== "function") return

  for (const cell of document.querySelectorAll(".jp-RenderedMarkdown")) {
    window.renderMathInElement(cell, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false },
        { left: "\\(", right: "\\)", display: false },
        { left: "\\[", right: "\\]", display: true },
      ],
      ignoredClasses: ["katex"],
      throwOnError: false,
    })
  }
})
