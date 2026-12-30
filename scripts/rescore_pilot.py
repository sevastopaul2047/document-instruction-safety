#!/usr/bin/env python3
"""Offline entry point; the inference module is intentionally not imported."""

from document_safety.rescore import main

if __name__ == "__main__":
    main()
