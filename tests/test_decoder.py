import pytest
from pathlib import Path
pytestmark = pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / 'node_modules/@gole-number-system/gole-core').exists(), reason='Run npm install to enable official-package integration tests')
from src.gole_reader.decoder import decode_tracking_id

def test_even_digits_preserve_leading_zeros():
    r=decode_tracking_id(['00','12','03'],expected_digits=6)
    assert r.tracking_number=='001203'

def test_odd_length_removes_only_format_pad():
    r=decode_tracking_id(['01','23'],expected_digits=3)
    assert r.tracking_number=='123'

def test_odd_id_with_real_leading_zero_uses_length_metadata():
    r=decode_tracking_id(['00','12'],expected_digits=3)
    assert r.tracking_number=='012'

def test_rejects_more_than_21_digits():
    with pytest.raises(ValueError): decode_tracking_id(['00']*11,expected_digits=22)
