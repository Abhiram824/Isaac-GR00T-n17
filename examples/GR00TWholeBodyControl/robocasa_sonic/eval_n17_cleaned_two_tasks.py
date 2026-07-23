#!/usr/bin/env python3
"""Backward-compatible entrypoint for the atomic closed-loop evaluator."""

from eval_n17_atomic_tasks import main


if __name__ == "__main__":
    raise SystemExit(main())
