
from pyspark.sql.functions import pandas_udf, spark_partition_id, col
from pyspark.sql.types import StringType

from clever_nlp.prompts import load_prompts

import asyncio, traceback, aiohttp
import pandas as pd

from pathlib import Path
def load_endpoints(endpoints_dir = "/home/bensonz.hdapte/.vllm/endpoints"):
  endpoints_dir = Path(endpoints_dir)
  files = sorted(endpoints_dir.glob("api-server-*"))

  return [f.read_text().strip() for f in files] 

def _inference(df, sc, endpoints, prompts, ):

  bc_prompts = sc.broadcast(prompts)
  bc_endpoints = sc.broadcast(endpoints)

  @pandas_udf(StringType())
  def format_prompts(snippets: pd.Series, concepts: pd.Series) -> pd.Series:
    prompts = bc_prompts.value

    def format_prompt(snippet, concept, ):
      prompt = prompts.get(concept)
      if prompt is None:
        return ""
      return f'''{prompt}
{snippet}

Output JSON:
{{
    "Label": <POSITIVE|NEGATIVE|NOT_APP>, 
    "Rationale": <Explain why the label was selected>
}}
'''

    return pd.Series([format_prompt(s, c) for s, c in zip(snippets, concepts)])



  @pandas_udf(StringType())
  def chat(prompts: pd.Series, pid: pd.Series) -> pd.Series:
    endpoints = bc_endpoints.value
    host = endpoints[pid.iloc[0] % len(endpoints)]


    sem = asyncio.Semaphore(16)

    async def call(session, p):
      if len(p) == 0:
        return ""
      async with sem:
        try:
          async with session.post(
                f"{host}/v1/chat/completions",
                json = {
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": 1024, 
                },
                timeout = aiohttp.ClientTimeout(total = 60),
                ) as resp:
            data = await resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
          return f"ERROR: {type(e).__name__}: {e}\n{traceback.format_exc()}"
    async def run_all():
      async with aiohttp.ClientSession() as session:
        return await asyncio.gather(*[call(session, p) for p in prompts])

    out = asyncio.run(run_all())
    return pd.Series(out)

  df = df.withColumn("pid", spark_partition_id()) \
         .withColumn("prompt", format_prompts(col("Snippet"), col("classSID"))) \
         .withColumn("response", chat(col("prompt"), col("pid")))
  return df

def run(spark, sc, cfg):

  endpoints = load_endpoints()
  prompts   = load_prompts()

  # print(endpoints)
  # import sys
  # sys.exit()
  df = spark.read.parquet(cfg.get("input_data"))
  df = _inference(df, sc, endpoints, prompts) 
  df.write.mode("overwrite").parquet(cfg.get("output_data"))
  df.show()
