"""Chroma's usage analytics never leave the machine."""

import logging

import utils.chroma_client  # noqa: F401  (importing applies the patch)
from chromadb.telemetry.product.posthog import Posthog


def test_chroma_product_telemetry_is_a_no_op():
    assert Posthog._direct_capture(object(), event=None) is None
    assert logging.getLogger("chromadb.telemetry.product.posthog").disabled
