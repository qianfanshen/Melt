"""Compatibility entry point for scripts invoking python heat_mpm/Run.py."""

if __name__ == "__main__":
    if not __package__:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from heat_mpm.cli import main

    main()
