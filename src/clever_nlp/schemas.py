
from pyspark.sql.types     import (
    ArrayType, 
    StructType, 
    StructField, 
    StringType, 
    IntegerType
)

hit_schema = ArrayType(StructType([
  StructField("term_id", StringType()),
  StructField("term", StringType()),
  StructField("term_class", StringType()),
  StructField("term_subclass", StringType()),
  StructField("start_idx", IntegerType()),
  StructField("end_idx", IntegerType()),
  StructField("context_hits",ArrayType(StructType([
    StructField("note_offset", IntegerType()),
    StructField("term_id", StringType()),
    StructField("term", StringType()),
    StructField("term_class", StringType()),
    StructField("term_subclass", StringType()),
    StructField("distance", IntegerType()),
  ]))),
  StructField("header_position", IntegerType()),
  StructField("header_text", StringType()),
]))

