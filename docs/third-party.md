# Third-party materials and redistribution review

| Material | How the candidate handles it |
| --- | --- |
| NuminaMath-1.5 | The upstream card records Apache-2.0. Shard digests, links and the project's method code are provided. Rights to source exam questions may require separate review. |
| External mathematical benchmarks and STEM subsets | Provider, version, SHA-256 and license information extracted from the acquisition records are in `configs/datasets.json`. Some historical cards list underlying rights as unspecified. Public views and masks reference IDs. |
| Qwen Base, official Instruct and external baselines | The registries identify upstream repositories, revisions, weight shards and tokenizers. Obtain each model under its own terms. Dataset and code rights are separate. |
| ToRL | A local, authorized author checkout is required. The loader validates the two source digests and parser digest before using the published template/parser. |
| Python libraries, Docker base image and binary wheels | Referenced by package version, wheel hash or image digest. Install from the original distributors. The operator supplies the GPU wheelhouse and the CPU image wheelhouse. |
| Project verifier, training code and executor | Local source mappings and original hashes are available in the provenance register. The owners must approve the project's code license and attribution before publication. |
| Final semantic review | The exact shared scoring instructions, generation settings and offline decision reader are provided. Judge payloads and decision files are held separately. |

The metadata registry records the license statement visible in the source audit. It is not a rights clearance for every underlying exam or model. The release candidate contains no original benchmark question or model checkpoint bundle. [NuminaMath upstream](https://huggingface.co/datasets/AI-MO/NuminaMath-1.5) · [Qwen Base upstream](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B) · [Dataset and version registry](../configs/datasets.json)

The repository-level decision is reserved to the authors. Apache-2.0 is a candidate for author-owned code if all contributors approve the grant and the notices for any adapted material. Model cards and source dataset licenses apply independently. For distributions listed with unknown rights, obtain the material from its publisher. The public package contains original method code, pinned dependency identifiers, aggregate measurements and limited prompt/configuration metadata. No dependency wheel, upstream model or external benchmark text is bundled.
