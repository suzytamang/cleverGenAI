

from clever_nlp.prompts import load_prompts

def test_load_prompts():
  prompts = load_prompts()
  print(prompts)
  assert len(prompts) > 0
