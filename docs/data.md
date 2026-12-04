# Data sources, selection and access

The training source is AI-MO's **NuminaMath-1.5**. Chinese K12 mathematics constitutes the largest provenance group, followed by Chinese olympiad mathematics. Source category and language of the presented question are distinct fields. The family pool contained 25,576 representatives. A further 84 gold-answer quarantines left 25,492 families eligible at the start of RL.

Obtain the upstream distribution directly from its publisher. The original run retained the dataset card and the three Parquet shard SHA-256 values. The upstream commit was not recorded with those files. The four content fingerprints identify the version actually used. [Official source](https://huggingface.co/datasets/AI-MO/NuminaMath-1.5) · [Frozen version record](../configs/numina.json)

## Historical processing

1. Dataset validity flags, parser-supported closed answers, length limits and image or diagram dependencies determine initial eligibility. Proofs and ambiguous or unverifiable answers are isolated. The procedure separately checks choice labels, closed-answer parsing and explicit final boxes where required.
2. The normalizer canonicalizes Unicode and presentation whitespace while preserving numbers, case, operators and constraints. Candidate retrieval combines exact identity, normalized text, validated source keys, token shingles, inverted indexes and MinHash-LSH. The recorded LSH uses 128 permutations, 16 bands of eight rows and 5-token shingles. The inverted index uses 10- and 13-token grams with a shorter 3-gram route.
3. Candidates are reviewed with Jaccard similarity, bilateral LCS coverage, formula or renaming evidence and comparison with protected families. The recorded review values include Jaccard 0.80 and LCS coverage 0.60. Family links combine verified duplicate evidence and carry forward protected membership. Fuzzy retrieval alone does not establish that two mathematical problems are the same.
4. Later contamination review distinguishes current RL exposure, possible pool members and development evaluation exposure. Semantic review compares objects, constraints and goals. Formal score tables select the explicitly named mask and retain the full-view denominator separately.

The original functions and thresholds are available in [the method sources](../src/data/) and [the frozen cleaning configuration](../configs/data_cleaning.json). These sources document the accepted procedure. The repository contains no public training-family index, per-generation question lists, cleaned dataset or rollout archive. No historical training question can be looked up by a locator supplied in this repository.

## Inputs to the framework

Historical study reproduction takes an operator-provided authorized bundle with separately sealed training prompts and answers, initial states and exclusion decisions, protected audit inputs, R0 provenance and per-profile protocol receipts. File-level hashes in `configs/text/` establish their identities. Uniform and shuffled reward share the historical ordered family schedule through R5. Its checksum is public and its contents are not distributed.

Formal external evaluation metadata includes public benchmark IDs, prompt hashes, aliases, dataset views and masks. Source versions, original publisher URLs and recorded rights information appear in [the external source registry](../configs/datasets.json). Each operator obtains authorized input text and references from the appropriate providers. Forty-nine physical questions require the reviewed reference value to match the final grading hash. A matching `prompts.jsonl` and `grading.jsonl` pair can be verified with `scripts/check_inputs.py`. This command reads the files and writes a checksum receipt. It does not produce questions or scores.
