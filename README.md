

# Installation

```
module load uv 

uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install .[spark] .
```


# Running sequencer

clever-nlp sequencer --engine local --config etc/config.yaml

# Running Clever

clever-nlp clever --engine local --config etc/config.yaml


