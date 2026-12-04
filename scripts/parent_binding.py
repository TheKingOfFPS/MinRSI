"""Verify locally reproduced Text lineage from committed, formal study and checkpoint identities."""
from layout import binding, read, require, sha


def text_identity(study, frozen):
    from rsi_common import digest
    return digest([dict(frozen,portable_release_sha256=binding()), read(study/"runtime.json"), "formal",
                   {p.name:sha(p) for p in study.glob("*.py")}])


def verify_text(study, checkpoint, frozen):
    root=checkpoint.resolve()
    require(root.parent == (study/"runs/formal/generations").resolve(), "Parent is outside the selected Text study")
    files=read(root/"SHA256.json")
    actual={str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p != root/"SHA256.json"}
    require(actual==set(files) and not any(p.is_symlink() for p in root.rglob("*")), "Invalid checkpoint members")
    for name,h in files.items():
        require(sha(root/name)==h, "Changed checkpoint member: "+name)
    st=read(root/"progress.json")
    require(st["binding"]==text_identity(study,frozen) and st["step"]==125*st["generation"]
            and st["offset"]==2000 and st["evaluated"] and root.name==f"R{st['generation']:02}", "Incomplete formal Text checkpoint")
    return st
