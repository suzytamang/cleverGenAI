from pyspark.sql.functions import pandas_udf
import pyspark.sql.functions as F
import pandas as pd 

from pyspark.sql.types     import (
    ArrayType, 
    StructType, 
    StructField, 
    StringType, 
    IntegerType
)

from .schemas import hit_schema

from clever_nlp.data import (
    load_headers,
    load_lexicon,
    load_concepts,
)

def make_automaton(lexicon, ):
  import ahocorasick
  auto = ahocorasick.Automaton()
  for term in lexicon:
    auto.add_word(term[1], term)
  auto.make_automaton()
  return auto

@pandas_udf(StringType())
def term_offsets(term: pd.Series, start_idx: pd.Series, hit_row: pd.Series, snippet: pd.Series) -> pd.Series:
  import re
  def process(t, idx, hits, snip):
    snip_lower = snip.lower()
    pattern = re.escape(t)
    offsets = [m.start() + 1 for m in re.finditer(pattern, snip_lower)]

    main_tag_positions = [h["distance"] for h in hits if  h["term"] == t]
    main_tag_index     = len([p for p in main_tag_positions if p < 0])

    try:
      return f"{idx}:{offsets}:{offsets[main_tag_index]}"
    except IndexError:
      return f"{idx}:-1"

  return pd.Series([process(t, idx, h, s) for t, idx, h, s in zip(term, start_idx, hit_row["context_hits"], snippet)])

def _sequencer(df, sc, main_terms, terms, headers, snippet_length):  
  bc_main_terms = sc.broadcast(main_terms)
  bc_terms      = sc.broadcast(terms)
  bc_headers    = sc.broadcast(headers)

  @pandas_udf(hit_schema)
  def find_hits(texts: pd.Series) -> pd.Series:
    import re

    context_size = 150
    END_TOKENS = set("():;,. ?!/-'\\")
    
    main_terms    = bc_main_terms.value
    auto          = make_automaton(main_terms)
    terms         = bc_terms.value
    context_auto  = make_automaton(terms)

    def only_longest_context(context_hits):
      longest = []
      for a in context_hits:
        note_offset_a, _, term_a, _, _, distance_a = a
        top_a = note_offset_a + len(term_a)
        is_longest = True
        for b in context_hits:
          if a == b:
            continue
          note_offset_b, _, term_b, _, _, distance_b = b
          top_b = note_offset_b + len(term_b)
          if note_offset_b <= note_offset_a and top_b >= top_a:
            is_longest = False
            break
        if is_longest:
          longest.append(a)
      return sorted(longest, key = lambda x: x[0])
    
    def only_longest_hits(hits):
      longest = []
      for a in hits:
        _, _, _, _, hit_a, end_a, _, _, _ = a
        is_longest = True
        for b in hits:
          if a == b:
            continue
          _, _, _, _, hit_b, end_b, _, _, _ = b
          if hit_b <= hit_a and end_b >= end_a:
            is_longest = False
            break
        if is_longest:
          longest.append(a)
      return sorted(longest, key = lambda x: x[4])
    
    def match_headers(context_hits, text_lower):
      if not context_hits:
        return context_hits
      max_end = max(hit[5] for hit in note_hits)
      header_text = text_lower[:max_end]
      header_index = []
      for header in bc_headers.value:
        for m in re.finditer(header + ":", header_text):
          header_index.append((m.start(), header))
      header_index = sorted(header_index, key = lambda x: x[0])
      result = []
      for hit in note_hits:
        assigned_header = None
        for (i, header) in header_index:
          if i > hit[5]:
            break
          assigned_header = (i, header)
        result.append((*hit, 
                       assigned_header[0] if assigned_header else None,
                       assigned_header[1] if assigned_header else None))
      return result
      
    def extract_context(left_snip, right_snip, hit, end):
      context_hits = []
      for i, snip in enumerate([left_snip, right_snip]):

        snip_lower = snip.lower()
        ls = len(snip)
        for end_idx, term in context_auto.iter(snip_lower):
          context_hit = end_idx - len(term[1]) + 1
          context_end = end_idx
          left_ok  = (context_hit <= 0) or (snip[context_hit-1] in END_TOKENS)
          right_ok = (context_end + 1 >= ls)
          if not right_ok:
            right_ok = (snip[context_end + 1] in END_TOKENS)
          
          if term[2] not in ["DOT", "PUNCT"]:
            if not (left_ok and right_ok):
              continue
          else:
            if term[2] == "DOT":
              if context_end + 1 < ls:
                if snip[context_end + 1].isdigit() and snip[context_hit-1].isdigit():
                  continue

          if i == 0:
            note_offset = hit - (len(left_snip) - context_hit)
          else:
            note_offset = end + context_hit
          distance = note_offset - hit
          
          context_hits.append((note_offset, *term, distance))
      if True: # PLACEHOLDER FOR LINE 197 args.include_shorter
        return only_longest_context(context_hits)
      return context_hits
    results = []
    for text in texts:
      try:
        text_lower = text.lower()
      except Exception as e:
        text_lower = ""

      note_hits = []
      for end_idx, term in auto.iter(text_lower):

        hit = end_idx - len(term[1]) + 1
        end = hit + len(term[1])
        left_ok  = (hit == 0) or (text_lower[hit - 1] in END_TOKENS)
        right_ok = (end >= len(text_lower)) or (text_lower[end] in END_TOKENS)
        if left_ok and right_ok:

          # Context terms
          left_snip  = text_lower[max(0, hit - context_size):hit]
          right_snip = text_lower[end:min(len(text_lower), end + context_size)]

          context_hits = extract_context(left_snip, right_snip, hit, end)
          note_hits.append((*term, hit, end, context_hits))

      results.append(
        only_longest_hits(match_headers(note_hits, text_lower))
      )
    return pd.Series(results)


  df  = df.withColumn("CleanedText", F.regexp_replace(F.col("ReportText"), r"[\r\n\t]", " "))
  df  = df.withColumn("hits", find_hits(F.col("CleanedText"))).filter(F.size("hits") > 0)
  df  = df.withColumn('hit_row', F.explode('hits'))
  df  = df.withColumn("term_label", F.col("hit_row.term_class"))
  df  = df.withColumn("term", F.col("hit_row.term"))
  df  = df.withColumn("TermSID", F.col("hit_row.term_id"))
  df  = df.withColumn("term_offset", F.col("hit_row.start_idx"))
  df  = df.withColumn("snippet", F.expr(f"substr(CleanedText, greatest(1, term_offset - {snippet_length}) + 1, length(term) + {2 * snippet_length})"))
  df  = df.withColumn("NoteAndSnipOffset", term_offsets(F.col("term"), F.col("term_offset"), F.col("hit_row"), F.col("snippet")))

  return df.drop("ReportText", "CleanedText", "ved_unix", )


def run(spark, sc, cfg, return_df = False):


  terms   = load_lexicon(cfg.get("lexicon_path"))
  headers = load_headers()

  concepts = cfg.get("concepts")
  if concepts is None:
    concepts = load_concepts(cfg.get("concepts_file"))

  main_terms = [x for x in terms if x[2] in concepts]

  df     = spark.read.parquet(cfg.get("input_data"))
  # df     = df.repartition(128)
  df     = _sequencer(df, sc, main_terms, terms, headers, cfg.get("snippet_length"))
  if return_df:
    return df

  df.write.mode("overwrite").parquet(cfg.get("output_data"))
