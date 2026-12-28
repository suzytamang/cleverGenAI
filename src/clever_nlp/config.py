


from pydantic import (
    BaseModel,
    FilePath,
    model_validator,
)



import yaml
from pathlib import Path

def load_config(path):
  if not path: 
    return {}
  return yaml.safe_load(Path(path).read_text())

class LLMConfig(BaseModel):
  input_data: str
  output_data: str
  engine: str = "local"
  master_url: str | None = None

  model_path: str | None = None
  prompt_path: str | None = None
  concepts: list[str] | None = None
  model_parallel_size: int | None = None
  tensor_parallel_size: int | None = None

class NLPConfig(BaseModel):
  input_data: str
  output_data: str
  engine: str = "local"
  master_url: str | None = None

  # Sequencer Arguments
  lexicon_path: FilePath | None = None
  concepts_file: FilePath | None = None
  concepts: list[str] | None = None
  snippet_length: int = 250
  context_length: int = 150
  include_shorter: bool = False


  # Clever Arguments
  neg_trig_path: FilePath | None = None
  na_trig_path: FilePath | None = None


  @model_validator(mode = "after")
  def check_concepts_exclusive(self, ):
    if self.concepts and self.concepts_file:
      raise ValueError("pass --concepts or --concepts-file, not both")
    return self

