
from importlib.resources import files
from pathlib import Path

import json, codecs 

def load_neg_trigs(load_path = None):
  text = files("clever_nlp.data").joinpath("neg_trigs.json").read_text()
  if load_path:
    text = Path(load_path).read_text()
  return json.loads(text)

def load_na_trigs(load_path = None):
  text = files("clever_nlp.data").joinpath("na_trigs.json").read_text()
  if load_path:
    text = Path(load_path).read_text()
  return json.loads(text)

def load_headers(load_path = None):
  if load_path is None:
    load_path = files("clever_nlp.data").joinpath("headers.txt")
  with codecs.open(load_path, "r", "utf-8") as file_id:
    headers = set([line.strip().lower() for line in file_id if line.strip().lower()])
  return headers 

def load_lexicon(load_path = None, ):
  if load_path is None:
    load_path = files("clever_nlp.data").joinpath("clever-dictionary-current.txt")
  with codecs.open(load_path, "r", "utf-8") as file_id:
    terms = [line.strip().split("|") for line in file_id]
  return terms


def load_concepts(load_path = None, ):
  if load_path is None:
    load_path = files("clever_nlp.data").joinpath("concepts.txt")
  with open(load_path, "r") as f:
    concepts = [line.strip() for line in f]
  return concepts

