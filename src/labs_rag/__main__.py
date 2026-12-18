"""labs_rag 命令行入口：仅提供 `--selftest`（不联网、不写库）。"""
from __future__ import annotations

import sys

from labs_rag import __version__


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in ("--selftest", "-s"):
        print("用法: python -m labs_rag --selftest")
        return 2
    print(f"labs_rag {__version__} 自检")
    import tempfile, pathlib
    from labs_core.config import load_settings
    from labs_rag import index as R
    with tempfile.TemporaryDirectory() as td:
        s = load_settings(root=pathlib.Path(td)); s.ensure_dirs()
        print(f"  LAYOUT_VERSION={R.LAYOUT_VERSION} 接口={[x for x in dir(R) if x.islower() and not x.startswith('_')][:6]}")
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
