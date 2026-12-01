"""Optional Rust acceleration.

`volcore` is the compiled Rust extension (product/rust/volcore). volplatform never requires
it: every accelerated function has a pure-Python reference, and the tests in tests/accel
check the two agree. Set VOLPLATFORM_NO_RUST=1 to force the Python path.
"""

from __future__ import annotations

import os

try:
    if os.environ.get("VOLPLATFORM_NO_RUST") == "1":
        raise ImportError("disabled by VOLPLATFORM_NO_RUST")
    import volcore as rust  # type: ignore[import-not-found]

    HAVE_RUST = True
except ImportError:
    rust = None
    HAVE_RUST = False

__all__ = ["HAVE_RUST", "rust"]
