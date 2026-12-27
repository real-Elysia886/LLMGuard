# Data, model and runtime acknowledgements

Application code is under [MIT](LICENSE). Third-party data and models retain their original terms. No GGUF weights, executables, raw server logs or parquet files are shipped.

## BANKING77

Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson and Ivan Vulić, [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/), 2020. [PolyAI BANKING77](https://huggingface.co/datasets/PolyAI/banking77/tree/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6) is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We retain label names and test label order, split the training partition, fit classifiers and add ranks, calibration margins, timings and metrics. The label material remains under CC BY 4.0. No endorsement is implied. See [triage.py](llmguard/triage.py) for the two file digests.

## Optional local inference

The separate read-only experiment uses [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) from Qwen. [Pinned inputs](scripts/qwen_base.py) list the exact revision, sizes and digests. [CPU manifest](evidence/refund-deploy-lock.json) records the locally merged Q8_0 digest and the runtime digest. This source distribution includes synthetic messages, our lexical heads and evaluation traces. It excludes the base model, tokenizer, LoRA adapters and merged weights. Use the upstream model terms when obtaining those files.

| Upstream | File used | SHA-256 |
| --- | --- | --- |
| [Qwen2.5-0.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) · Apache-2.0 | `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| [Qwen2.5-1.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) · Apache-2.0 | `qwen2.5-1.5b-instruct-q4_k_m.gguf` | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` |
| [BAAI BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) · MIT | `bge-small-en-v1.5-q8_0.gguf` | `ec38e8da142596baa913124ae50550de284b6916bf59577ef2f0cb9660c2f514` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/0376b39f9) · MIT | `llama-server.exe` build 13712 Windows x86_64 | `f73f616139e260b58e1d66f5621f739fb866d039e986bc04aed04d8eaa54bf42` |

Use `Get-FileHash -Algorithm SHA256` to check local files. The Qwen2.5 workbench uses mean pooling for embeddings. The [Qwen3 experiment](scripts/refund_q8.py) uses last-token pooling with a terminal token. BGE uses CLS pooling. Different quantizations can share the same name. Each fitted head requires the exact file digest. Other CPU builds may yield different floating point results. Follow the model cards and [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) for model use.

## External intent contrast

The [CLINC150 dataset](https://github.com/clinc/oos-eval) by Stefan Larson and coauthors (2019), [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://aclanthology.org/D19-1131/), is licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). See [license text](evidence/clinc-LICENSE.txt). [Our subset](evidence/clinc-oos.json) preserves the English out-of-scope utterances in source order from the full JSON and omits the repeated label. [The stress test](scripts/refund_shift_data.py) replaces digits with the word “number” for composites, then joins the utterances to fictional refund instructions. Original standalone utterances are a separate check. The source license applies to this material. There is no endorsement by the authors.

## Independent support transfer

The same Bitext terms cover the later instruction subsets, the saved initial selection and the composite examples in the offline viewers. [Study 13 intake](docs/refund-span-intake.md) records how two template requests received fictional order and amount fields. The [parallel test selection](evidence/span/parallel.json) carries the original MASSIVE IDs and text. Later trials also combine those fragments with fictional tickets in multiple positions. Those variants share their source and are dependent observations.

The transfer ablation uses a balanced subset of the [Bitext customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset), revision `430d1a89bd93bd1fa23c16f29dd53e73f0087443`, released under [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). `evidence/bitext-refund.json` retains only selected instructions, intents and deterministic fictional carrier fields. The source file digest and split are recorded in that manifest. The complete license text is in `evidence/bitext-LICENSE.txt`. The corpus fits a read-only semantic head and does not grant the model order, approval or ledger access.

## Bilingual context evaluation

The [study 14](evidence/components/outside.json), [study 15](evidence/token/outside.json) and [study 16](evidence/sequence/external.json) selections use the same MASSIVE license and attribution below. Study 16 inserts or substitutes the selected utterances in fictional complaints. The offline viewer preserves the notice under 证据与复现. Paired languages and placements share a source.

The later BANKING77 evidence also includes selected English utterances in their original splits. We deduplicate the text, substitute numbers when composing messages, append fictional instructions and add routing labels. The original sentences and label names remain subject to CC BY 4.0.

[MASSIVE](https://huggingface.co/datasets/AmazonScience/massive), Amazon Science, FitzGerald et al. (2022), based on SLURP, is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [paired subset](evidence/massive-dialogue.json) preserves selected Chinese and English test utterances, IDs, intents and scenarios, with the source revision and file hashes. We omit annotator metadata, replace digits in composite variants and add synthetic refund messages. Derived evaluation labels are ours. These examples do not establish an actual refund intention or imply endorsement.
