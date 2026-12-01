#!/usr/bin/env bash
# Build and test the OCaml payoff DSL. Needs opam with the "volplat" switch (OCaml 5.3).
# The binary lands at _build/default/bin/main.exe, which volplatform.contracts finds.
set -euo pipefail
cd "$(dirname "$0")"
export OPAMROOT="${OPAMROOT:-D:\opam}"
# opam's internal Cygwin holds the MinGW gcc that ocamlopt uses to assemble and link.
export PATH="$(cygpath -u "$OPAMROOT")/.cygwin/root/bin:$PATH"
OPAM="${OPAM:-$(command -v opam || ls "$LOCALAPPDATA"/Microsoft/WinGet/Packages/OCaml.opam*/opam.exe | head -1)}"
"$OPAM" exec --switch volplat -- dune build
"$OPAM" exec --switch volplat -- dune test
