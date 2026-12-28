


from clever_nlp.data import (
    load_neg_trigs, 
    load_na_trigs, 
    load_headers,
)

def test_neg_trigs_loads():
  data = load_neg_trigs()
  assert isinstance(data, (list, dict))
  assert len(data) > 0

def test_na_trigs_loads():
  data = load_na_trigs()
  assert isinstance(data, (list, dict))
  assert len(data) > 0

def test_header_loads():
  data = load_headers()
  assert len(data) > 0
