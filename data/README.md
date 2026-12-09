# Data

The corpus is the public Hugging Face documentation dataset [`m-ric/huggingface_doc`](https://huggingface.co/datasets/m-ric/huggingface_doc), with 2,647 pages. The notebook looks for a local CSV export named `RAG_BCS_Dataset.csv`, either in this folder or at `DATA_PATH`. If it doesn't find one, it falls back to downloading the dataset from the Hub. The first 500 pages are indexed, which gives 5,535 chunks.
