# Heat inputs and solver answers

These files turn AMS recordings into cases the model can learn from. A case contains current mesh/temperature inputs and next-step temperature changes.

| File or directory | What it does |
| --- | --- |
| [__init__.py](__init__.py) | Identifies the heat_example.data package. |
| [contract.py](contract.py) | Names the supported heat columns and checks array shapes, directed geometry, boundary flags, and solver targets. |
| [corpus.py](corpus.py) | Corpus reads dataset_index.json, checks fingerprints and group separation, and yields graph/answer pairs. |
| [normalization.py](normalization.py) | Computes training averages/spreads and checks saved statistics belong to the chosen training data. |
