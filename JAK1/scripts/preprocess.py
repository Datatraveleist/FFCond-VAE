#!/usr/bin/env python3
"""Preprocess molecular trees for model training."""

import runpy

import _bootstrap  # noqa: F401


if __name__ == "__main__":
    runpy.run_module("fragcond_vae.data.preprocess", run_name="__main__")
