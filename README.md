# HalluVision

Code for **"Measuring Hallucination in Large Language Models for Cyber Threat Intelligence:
An Exploratory Study"** (Song, Lee, Kim, Choi, Kim; *Computers and Electrical Engineering*, 2026).

HalluVision measures how far LLM-generated summaries and short answers drift from the
cyber threat intelligence (CTI) article they were generated from.

1. **data_scraper/** collects Threatpost articles with Selenium.
2. **llm_proxy/** asks a model for an abstractive summary and five entity-typed answers
   (gpt-3.5-turbo, gpt-4o-mini, or Meta-Llama-3-8B-Instruct).
3. **preprocessor/** extracts `Malware, System, Indicator, Vulnerability, Organization`
   entities with a fine-tuned CyNER model.
4. **analyzer/** scores each document with three metrics — cosine similarity
   (jina-embeddings-v3), entity answer-matching precision/recall, and frequency-based
   entity similarity — and compares models with a paired bootstrap.

## Install

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...        # or put it in .env (see .env.example)
```

Entity extraction needs CyNER and the fine-tuned checkpoint:

```bash
pip install git+https://github.com/aiforsec/CyNER nltk
huggingface-cli download Ricky-dev/halluvision-cyner-xlmr-base --local-dir cyner_ckpt
```

## Run the pipeline

```bash
./run_pipeline.sh                # or: python main.py --help
```

This scrapes the articles in `datasets/threatpost_urls.txt`, generates summaries and answers,
and evaluates the answers against `datasets/ground_truth_ner.json`. Results go to
`pipeline_output/`.

Summary-side entities used in the paper come from CyNER, not from the pipeline's built-in
keyword matcher:

```bash
python -m preprocessor.cyner_ner --ckpt cyner_ckpt \
    --input datasets/llm_results_gpt4o_mini_2503.json \
    --text-key summary_text --output results/summary_ner_gpt4omini.json
```

## Data

`datasets/` holds the Threatpost URL list, the CyNER ground truth
(4,940 articles), and a 10-article sample of the outputs of both OpenAI models. File names carry run dates:
`*_2503*` is **gpt-4o-mini** and `*_250427*` is **gpt-3.5-turbo**.
The article text (`original_text`) is replaced with `[REDACTED]` for copyright reasons;
obtain the articles by crawling the URLs in `datasets/threatpost_urls.txt` (`./run_pipeline.sh`).
The full dataset, including the human-validation labels, is on Mendeley Data.

## Citation

```bibtex
@article{song2026halluvision,
  title   = {Measuring Hallucination in Large Language Models for Cyber Threat Intelligence: An Exploratory Study},
  author  = {Song, Seungho and Lee, Donggyu and Kim, Jaehan and Choi, Jiyoung and Kim, Jinwoo},
  journal = {Computers and Electrical Engineering},
  year    = {2026}
}
```

## License

MIT (see `LICENSE`). The data is released under CC BY 4.0.
