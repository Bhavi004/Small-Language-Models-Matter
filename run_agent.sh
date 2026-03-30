#!/bin/bash

# Set PYTHONPATH to the current directory to allow imports from slmm package
export PYTHONPATH=$PYTHONPATH:$(pwd)

# Suppress Node.js deprecation warnings from Playwright (DEP0169 url.parse etc.)
export NODE_NO_WARNINGS=1
export NODE_OPTIONS="--no-deprecation"

# Run through main.py so MLX model loading and other startup logic runs correctly
poetry run python -m slmm.main
