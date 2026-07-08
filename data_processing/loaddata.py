#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compatibility wrapper for the official single-task/regression loader.

For submission/maintenance, `loaddata_unified.py` is the authoritative implementation.
This file preserves the legacy import path:

    from data_processing.loaddata import load_data

without duplicating split/file-routing logic.
"""

from __future__ import annotations

from data_processing.loaddata_unified import load_data  # re-export official loader

__all__ = ["load_data"]
