"""The low-memory attention for old cards gives the same result and leaves newer cards alone."""

import pytest
import torch
import torch.nn.functional as F
from transformers.integrations import sdpa_attention

from src.models.vlm import _attend_in_float32_on_old_cards


@pytest.fixture
def card(monkeypatch):
    # monkeypatch puts the original functions back after the test
    monkeypatch.setattr(F, "scaled_dot_product_attention", F.scaled_dot_product_attention)
    monkeypatch.setattr(sdpa_attention, "use_gqa_in_sdpa", sdpa_attention.use_gqa_in_sdpa)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    return lambda version: monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: version)


def test_old_card_computes_attention_in_float32(card, monkeypatch):
    plain, seen = F.scaled_dot_product_attention, []

    def spy(*args, **kwargs):
        seen.append({x.dtype for x in [*args, *kwargs.values()] if torch.is_tensor(x)})
        return plain(*args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy)
    card((7, 5))
    _attend_in_float32_on_old_cards()
    _attend_in_float32_on_old_cards()  # twice must not wrap twice
    torch.manual_seed(0)
    x, mask = torch.randn(1, 2, 16, 8).bfloat16(), torch.zeros(1, 1, 16, 16).bfloat16()
    out = F.scaled_dot_product_attention(x, x, x, attn_mask=mask)
    assert seen == [{torch.float32}]
    assert out.dtype == torch.bfloat16
    assert torch.allclose(out.float(), plain(x.float(), x.float(), x.float()), atol=0.02)
    assert not sdpa_attention.use_gqa_in_sdpa(None, x, x)


def test_newer_card_is_not_changed(card):
    before = F.scaled_dot_product_attention, sdpa_attention.use_gqa_in_sdpa
    card((8, 6))
    _attend_in_float32_on_old_cards()
    assert (F.scaled_dot_product_attention, sdpa_attention.use_gqa_in_sdpa) == before
