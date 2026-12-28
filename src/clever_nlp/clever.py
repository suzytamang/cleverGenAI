
from pyspark.sql.functions import pandas_udf
from pyspark.sql.types import (
    StringType,
    ArrayType,
)

import pyspark.sql.functions as F
import pandas as pd 

from . import sequencer

from clever_nlp.data import (
    load_na_trigs,
    load_neg_trigs,
)

@pandas_udf(StringType())
def get_tag_seq(document_id: pd.Series, hit_row: pd.Series,) -> pd.Series:
  def process(document_id, hits, term_class):
    if hits is None or len(hits) == 0:
      return "NONE"
    
    sorted_hits = sorted(hits, key = lambda x: x["distance"])
    sem = 0
    fullseq = ""
    for hit in sorted_hits:
      tmpclass = hit["term_class"]
      tmppos   = hit["distance"]
      if tmppos < 0:
        fullseq = tmpclass if fullseq == "" else fullseq + "_" + tmpclass
      if tmppos > 0 and sem == 1:
        fullseq = fullseq + "_" + tmpclass
      if tmppos > 0 and sem == 0:
        if fullseq == "":
          fullseq = "#" + term_class + "#" + "_" + tmpclass
        else:
          fullseq = fullseq + "_" + "#" + term_class + "#" + "_" + tmpclass
        sem = 1
    if sorted_hits[-1]["distance"] < 0:
      fullseq = fullseq + "_" + "#" + term_class + "#"
    return fullseq
  return pd.Series([process(i, h, t) for i, h, t in zip(document_id, hit_row["context_hits"], hit_row["term_class"])])




def _clever(df, sc, neg_trigs, na_trigs):

  bc_neg_trigs = sc.broadcast(neg_trigs)
  bc_na_trigs  = sc.broadcast(na_trigs)

  @pandas_udf(ArrayType(StringType()))
  def assign_label(tag_seq: pd.Series, term_classes: pd.Series) -> pd.Series:
    def format_seq(seq, tc):
      lseq = None
      rseq = None

      if "_#" + tc + "#_" in seq:
        tmp = seq.split("_#" + tc + "#_")
        lseq = tmp[0].split("_")
        rseq = tmp[1].split("_")
      elif "_#" + tc + "#" in seq:
        tmp = seq.split("_#" + tc + "#")
        lseq = tmp[0].split("_")
      elif "#" + tc + "#_" in seq:
        tmp = seq.split("#" + tc + "#_")
        rseq = tmp[1].split("_")
      return [lseq, rseq]
    
    def check_sentence(lseq, rseq):
      if lseq is None and rseq is None:
        return 1
      elif lseq is None:
        return 1 if "DOT" == rseq[0] else 0
      elif rseq is None:
        return 1 if "DOT" == lseq[-1] else 0
      elif "DOT" == lseq[-1] and "DOT" == lseq[0]:
        return 1
      return 0
    
    def clever_rule(cseq, tc, neg_trigs, na_trigs):
      pos, neg, na = "POSITIVE", "NEGATIVE", "NOT_APP"
      lseq = cseq[0]
      rseq = cseq[1]

      llseq = 0 if lseq is None else len(lseq)
      lrseq = 0 if rseq is None else len(rseq)

      for trigs, label in [(neg_trigs, neg), (na_trigs, na)]:
        for tag in trigs:
          if llseq > 0:
            pre1 = lseq[llseq - 1 ]
            if pre1 == tag:
              return [label, tag]
          if lrseq > 0:
            if rseq[0] == tag:
              return [label, tag]
          if llseq > 2:
            pre2 = lseq[llseq - 2]
            if pre2 == tag and lseq[llseq - 1] != "DOT":
              return [label, tag]
          if llseq > 3:
            pre3 = lseq[llseq - 3]
            if pre3 == tag and lseq[llseq - 1] != "DOT":
              return [label, tag]
      return [pos, tc]

    all_neg_trigs = bc_neg_trigs.value
    all_na_trigs  = bc_na_trigs.value

    def process(seq, tc):
      neg_trigs = all_neg_trigs.get(tc, [])
      na_trigs  = all_na_trigs.get(tc, [])

      if seq == "NONE":
        return ["POSITIVE", tc]
      cseq = format_seq(seq, tc)
      if cseq == [None, None]:
        return ["POSITIVE", tc]
      if check_sentence(cseq[0], cseq[1]) == 1:
        return ["POSITIVE", tc]
      return clever_rule(cseq, tc, neg_trigs, na_trigs)
    return pd.Series([process(s, t) for s, t in zip(tag_seq, term_classes)])

  df = df.withColumn("tag_seq", get_tag_seq(F.col("TIUdocumentSID"), F.col("hit_row")))
  df = df.withColumn("clever_label", assign_label(F.col("tag_seq"), F.col("term_label")))
  
  df = df.withColumn("omit_reason",
         F.when(F.col("TIUstandardTitle").contains("GROUP"), "OMIT 1")
          .when(F.length(F.col("snippet")) - F.length(F.regexp_replace(F.col("snippet"), r"\(", "")) > 4, "OMIT 2")
          .when((F.length(F.col("snippet")) - F.length(F.regexp_replace(F.col("snippet"), r" x ", ""))) / 3 > 3, "OMIT 3")
          .when(F.length(F.col("snippet")) - F.length(F.regexp_replace(F.col("snippet"), r"\[", "")) > 2, "OMIT 4")
          .when(F.length(F.col("snippet")) - F.length(F.regexp_replace(F.col("snippet"), r"\?", "")) > 1, "OMIT 5")
          .when(
            (F.length(F.col("snippet")) - F.length(F.regexp_replace(F.lower(F.col("snippet")), "yes", ""))) / 3 + 
            (F.length(F.col("snippet")) - F.length(F.regexp_replace(F.lower(F.col("snippet")), "denied", ""))) / 6 + 
            (F.length(F.col("snippet")) - F.length(F.regexp_replace(F.lower(F.col("snippet")), "no", ""))) / 2 > 3, "OMIT 6")
          .when(F.col("snippet").contains("_x_"), "OMIT 7")
          .when(F.col("snippet").contains("'y'"), "OMIT 8")
          .when(F.col("snippet").contains(" n "), "OMIT 9")
          .when(
            (F.length(F.col("snippet")) - F.length(F.regexp_replace(F.lower(F.col("snippet")), "during the past month", ""))) / 21 + 
            (F.length(F.col("snippet")) - F.length(F.regexp_replace(F.lower(F.col("snippet")), "most of the day", ""))) / 15 + 
            (F.length(F.col("snippet")) - F.length(F.regexp_replace(F.lower(F.col("snippet")), "nearly every day", ""))) / 16 > 1, "OMIT 13")
          .otherwise(None)
  )
  df = df.withColumn("SnippetID", F.concat(F.col("term_label"), F.lit("-"), F.monotonically_increasing_id())) \
                           .withColumn("RuleLabel", F.col("clever_label")[0]) \
                           .filter(F.col("omit_reason").isNull())
  df = df.withColumnRenamed("patientSID", "PatientSID")  \
                           .withColumnRenamed("snippet", "Snippet")  \
                           .withColumnRenamed("term_label", "ClassSID")

  return df 

def run(spark, sc, cfg, ):
  neg_trigs = load_neg_trigs(cfg.get("neg_trigs_path"))
  na_trigs  = load_na_trigs(cfg.get("na_trigs_path"))

  df = sequencer.run(spark, sc, cfg, return_df = True, )
  df = _clever(df, sc, neg_trigs, na_trigs)

  df.write.mode("overwrite").parquet(cfg.get("output_data", ))

