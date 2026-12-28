

import os, sys, subprocess, time, atexit

os.environ["PYSPARK_PYTHON"]        = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

def build_local_session(cpus = None):

  from pyspark.sql import SparkSession
  if cpus is None:
    cpus = os.environ.get("SLURM_CPUS_PER_TASK", "*")
  return (
      SparkSession.builder
      .appName("clever-nlp-local")
      .master(f"local[{cpus}]")
      .config("spark.driver.memory", "128g")
      .config("spark.local.dir", os.path.join("/dev/shm", os.environ.get("USER"), "spark"))
      .getOrCreate()
  )

def build_standalone_session(cfg):
  pass

def get_session(cfg):
  engine = cfg.get("engine") or "local"

  match engine:
    case "local":
      return build_local_session()
    case "standalone":
      return build_standalone_session(cfg)
    case "spark":
      from pyspark.sql import SparkSession
      return SparkSession.builder.getOrCreate()
    case _:
      raise ValueError(f"[ERROR] Unknown Engine: {engine}")
