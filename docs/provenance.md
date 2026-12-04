# From accepted experiments to release code

The relative locator and SHA-256 of each copied module or selected function are in [the source register](../provenance/sources.csv). The register identifies the original bytes. [The release manifest](../SHA256SUMS) identifies the packaged bytes after portability changes. A locator beginning with `replication-archive/` or `protocol-archive/` identifies a separate archived workspace. The accepted-kernels locator points to the full-vocabulary entropy kernel independently pinned by configs/entropy.json. These labels convey provenance without embedding an operator's workstation path.

| Release component | Evidence and adaptation |
| --- | --- |
| `src/text/`, `profiles/dynamic-s2/`, `profiles/dynamic-s3/` | Original Dr. GRPO trainer, adapter reload, math verifier, curriculum and checkpoint code. Missing local seed modules were recovered from the sealed replication bundle and matched to their accepted hashes. |
| `profiles/uniform/`, `profiles/shuffled/` | Accepted Uniform and reward-assignment runs. The release keeps the separate optimization and audit records and the exact course checksum. |
| `src/online/`, `profiles/online-*/` | Seed 1 R6 release dcd09214cfcb, R7+ d02078b0ab43, Seed 2 release 835f9cdd2573 and Seed 3 release 595de0a92f43. The profiles preserve their session protocol, seed mapping, parent, sampler, on-policy validation and checkpoint transactions. |
| `executor/` | Frozen guest, OS process supervisor, C driver, base image and wheels. R6 has its own supervisor. Build and launch paths are supplied by the operator. |
| `src/formal/`, `profiles/formal-online/`, `profiles/zero-shot/` | The verified formal96 batch planner, native and official template encoders, worker attestation, physical-parent decoding and response checks. ToRL author-source input is verified before use. |
| `src/scoring/` | Project's archived outcome verifier modules and external v2.1 judge-independent code. The separated CPU interpreter checks the packaged module identities. |
| `src/analysis/`, `src/data/` | Frozen fence classification, entropy kernels, matched R17 event state, quality selection, normalization, duplicate detection and family-link routines. |
| `scripts/` | Portable entry points, offline aggregation, checksum/I/O and paper figure helpers. These are release adaptations. They use fresh run directories and bind their own source identity. |

Portability adaptations replace private absolute paths, hardware UUIDs and host endpoints with validated inputs. The Text resume wrapper imports the existing JSONL reader used on checkpoint replay. The runtime discriminates the two official Instruct-TIR termination routes and accepts the pinned Transformers BatchEncoding semantics for DeepScaleR. New collection code does not establish a new benchmark score or claim independent token-for-token replay of a GPU run.

Whole-file fingerprints are published for protected study artifacts. Training sources, family IDs, ordered selections and checkpoints can be verified by an authorized holder without shipping their contents.

The ScafRSI components use the frozen supervised candidate-selection, sampling, fitting and merge code. The portable loop combines the original staged continuations into one study, retaining 22 generations and the three recorded seeds. [Public statistics](../results/release.json) are explicit column projections of the final outcome release. For the external masks an alias counts within its original benchmark, including repeated physical IDs. Each physical ID contributes once to the all-unique total.
