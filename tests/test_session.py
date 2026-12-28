


from clever_nlp.session import build_local_session


def test_local_session_works():
  spark = build_local_session()
  df = spark.range(5)
  assert df.count() == 5
  spark.stop()
