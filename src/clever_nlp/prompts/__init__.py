
from importlib.resources import files
from pathlib import Path
import json

def load_prompts(load_path = None):
  load_path = files("clever_nlp.prompts").joinpath("manifest.jsonl")
  with open(load_path, "r") as f:
    rows = [json.loads(line.strip()) for line in f]

  return {
      k:files("clever_nlp.prompts").joinpath(v).read_text() for row in rows for k, v in row.items() 
  }
