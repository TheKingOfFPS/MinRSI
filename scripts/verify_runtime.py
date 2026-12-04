"""Verify the formal4090 installed artifacts before creating a GPU worker."""
from importlib import metadata,util
from pathlib import Path
from layout import ROOT,read,require,sha


def check_components():
    cfg=read(ROOT/"configs/formal96/software.json")
    names={"torch":"torch","vllm":"vllm","triton":"triton","transformers":"transformers","peft":"peft",
           "tokenizers":"tokenizers","flashinfer-python":"flashinfer"}
    for d,pin in cfg["packages"].items():
        spec=util.find_spec(names[d])
        require(spec and spec.origin and metadata.version(d)==pin["version"] and sha(Path(spec.origin))==pin["module_sha256"],
                "Formal96 environment mismatch: "+d)
    root=Path(util.find_spec("vllm").origin).parent
    for name,pin in cfg["source_files"].items():
        require(sha(root/name)==pin,"Formal96 component mismatch: "+name)


if __name__=="__main__":
    check_components()
