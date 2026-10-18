"""a_zh_seedvc_v2anon: Seed-VC v2 in anonymization-only mode. Implementation shared with a_zh_seedvc.

The implementation is loaded by file path under a unique module name, so this works no matter which
other `anonymize` modules are already imported (e.g. on the website, which loads every system).
"""

import importlib.util
import sys
from pathlib import Path

_IMPL = Path(__file__).resolve().parents[1] / "a_zh_seedvc" / "anonymize.py"
_NAME = "a_zh_seedvc_impl"

if _NAME in sys.modules:
    _impl = sys.modules[_NAME]
else:
    _spec = importlib.util.spec_from_file_location(_NAME, _IMPL)
    _impl = importlib.util.module_from_spec(_spec)
    sys.modules[_NAME] = _impl
    _spec.loader.exec_module(_impl)

anonymize = _impl.anonymize_v2anon
