

from pathlib import Path
def load_endpoints(endpoints_dir = "/home/bensonz.hdapte/.vllm/endpoints"):
  endpoints_dir = Path(endpoints_dir)
  files = sorted(endpoints_dir.glob("api-server-*"))

  return [f.read_text().strip() for f in files] 


import requests
def is_alive(endpoint, timeout = 5):
  try:
    resp = requests.get(f"{endpoint}/health", timeout = timeout)
    return resp.status_code == 200
  except requests.RequestException:
    return False


def test_load_endpoints():
  endpoints = load_endpoints()
  print(endpoints)
  assert len(endpoints) > 0



def test_vllm_is_alive():
  endpoints = load_endpoints()

  for endpoint in endpoints:
    assert is_alive(endpoint)

