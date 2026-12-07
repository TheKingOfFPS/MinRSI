import csv
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fetch


class PublishedAdapters(unittest.TestCase):
    def test_registered_weight_and_portable_config(self):
        with (ROOT / "manifests/checkpoints.csv").open(newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["hub_subfolder"]]
        self.assertEqual(len(rows), 97)
        for row in rows:
            entry = fetch.adapter_entry(row["hub_subfolder"])
            self.assertEqual(entry["files"]["adapter_model.safetensors"], row["adapter_sha256"])
            self.assertEqual(entry["files"]["adapter_config.json"], row["portable_config_sha256"])
        for key in (None, "", "minrsi/text/seed1/R00", "../R14"):
            with self.assertRaises(ValueError):
                fetch.adapter_entry(key)

    def test_download_preserves_identity_and_rejects_changed_files(self):
        entry = fetch.adapter_entry("minrsi/text/seed1/R14")
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            cached = directory / "cached"
            cached.write_bytes(b"test fixture")
            digest = hashlib.sha256(cached.read_bytes()).hexdigest()
            entry["files"] = {name: digest for name in entry["files"]}
            dest = directory / "out"
            cli = ["fetch.py", "adapter", "--checkpoint", entry["subfolder"], "--out", str(dest)]
            from types import ModuleType
            hub = ModuleType("huggingface_hub")
            with patch.dict(sys.modules, huggingface_hub=hub), patch.object(
                hub, "hf_hub_download", create=True, return_value=str(cached)
            ) as download, patch.object(fetch, "adapter_entry", return_value=entry), patch.object(sys, "argv", cli):
                fetch.main()
                fetch.main()
                self.assertEqual(download.call_count, 2)
                for name in entry["files"]:
                    download.assert_any_call(repo_id=entry["repo"], revision=entry["revision"],
                                             repo_type="model", filename=name, subfolder=entry["subfolder"])
                    self.assertEqual((dest / name).read_bytes(), cached.read_bytes())
                (dest / "adapter_config.json").write_bytes(b"modified")
                with self.assertRaisesRegex(ValueError, "Existing file differs"):
                    fetch.main()
