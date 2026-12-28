

import argparse

from .session import get_session
from .config import (
    load_config, 
    NLPConfig,
    LLMConfig,
)
from . import (
    sequencer,
    clever,
    inference,
)


def common_args():
  p = argparse.ArgumentParser(add_help = False)
  p.add_argument("--config", default = None)
  p.add_argument("--engine", choices = ["local", "standalone", "spark"], default = None)
  p.add_argument("--master-url", default = None)
  p.add_argument("--input-data", default = None)
  p.add_argument("--output-data", default = None)
  return p

def clever_args():
  p = argparse.ArgumentParser(add_help = False)
  p.add_argument("--na-terms",  default = None)
  p.add_argument("--neg-terms", default = None)
  return p

def sequencer_args():
  p = argparse.ArgumentParser(add_help = False)
  p.add_argument("--snippet-length", type = int, default = None)
  p.add_argument("--lexicon-path", default = None)
  p.add_argument("--concepts", nargs="+", default = None)
  p.add_argument("--concepts-file", default = None)
  p.add_argument("--include-shorter", action = "store_true", default = None)
  return p

def llm_args():
  p = argparse.ArgumentParser(add_help = False)
  p.add_argument("--model-path", type = str, default = None)
  p.add_argument("--prompt-path", type = str, default = None)
  p.add_argument("--concepts", nargs="+", default = None)
  p.add_argument("--model-parallel-size", type = int, default = None)
  p.add_argument("--tensor-parallel-size", type = int, default = None)
  return p 


def merge(args, cfg):

  def _merge(merged, ):
    for k, v in vars(args).items():
      if v is not None and k not in {"command", "config"}:
        merged[k.replace("-", "_")] = v
    return merged
  common = cfg.get("general", {})

  section = cfg.get(args.command, {})

  if args.command in ["clever"]:
    seq = cfg.get("sequencer", {})
    return NLPConfig(**_merge({**common, **seq, **section}))

  if args.command in ["llm"]:
    return LLMConfig(**_merge({**common, **section}))

  return NLPConfig(**_merge({**common, **section}))


def build_parser():
  p       = argparse.ArgumentParser(add_help = False)
  sub     = p.add_subparsers(dest = "command", required = True)
  shared  = [common_args(), clever_args()]

  sub.add_parser("sequencer", parents = shared + [sequencer_args()])
  sub.add_parser("clever", parents = shared + [sequencer_args()])
  sub.add_parser("llm", parents = [common_args(), llm_args()])

  return p

def main():
  parser  = build_parser()
  args    = parser.parse_args()
  cfg     = load_config(args.config)
  params  = merge(args, cfg).model_dump()

  match args.command:
    case "sequencer":
      target = sequencer
    case "clever":
      target = clever
    case "llm":
      target = inference 
    case _:
      raise ValueError(f"Unknown Command: {args.command}")

  # Run the target code ...
  spark = get_session(params)
  sc    = spark.sparkContext
  target.run(spark, sc, params)





