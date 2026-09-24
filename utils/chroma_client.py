"""Factory for a telemetry-silenced Chroma PersistentClient."""

import io
import contextlib
import logging
import chromadb
from chromadb.telemetry.product.posthog import Posthog


def _disable_product_telemetry() -> None:
    """Make Chroma's product analytics a no-op. `anonymized_telemetry=False`
    below should already stop it, but this guarantees memory usage events never
    leave the machine and silences the telemetry logger's error noise."""
    logging.getLogger("chromadb.telemetry.product.posthog").disabled = True

    def _noop_direct_capture(self, event):
        return None

    Posthog._direct_capture = _noop_direct_capture


_disable_product_telemetry()


def make_chroma_client(path: str) -> chromadb.PersistentClient:
    """Create a ChromaDB PersistentClient, suppressing telemetry noise."""
    settings = chromadb.Settings(anonymized_telemetry=False)
    with contextlib.redirect_stderr(io.StringIO()):
        return chromadb.PersistentClient(path=path, settings=settings)
