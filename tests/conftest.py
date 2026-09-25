"""Keep the test suite away from real memories: config.py reads YAADEIN_DATA_DIR
once at import, and pytest loads this file before any test module imports it,
so every store, extract log and spend ledger a test opens lives in a throwaway
folder, even when a test forgets to pass its own tmp_path."""

import os
import tempfile

os.environ["YAADEIN_DATA_DIR"] = tempfile.mkdtemp(prefix="yaadein-tests-")
