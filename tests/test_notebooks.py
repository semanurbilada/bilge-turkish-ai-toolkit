"""Colab bağlantılarını ve paylaşım ayarlarını model çalıştırmadan denetle."""

import ast
import hashlib
import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
COLAB = "https://colab.research.google.com/github/semanurbilada/bilge-turkish-ai-toolkit/blob"
PUBLIC = (
    "01_bilge_embedding_1b.ipynb",
    "02_bilge_9b_base.ipynb",
    "03_bilge_gemma3_27b_translate.ipynb",
)


class NotebookTests(unittest.TestCase):
    def test_colab_links(self):
        home = (ROOT / "README.md").read_text(encoding="utf-8")
        guide = (NOTEBOOKS / "README.md").read_text(encoding="utf-8")
        for name in PUBLIC:
            self.assertTrue((NOTEBOOKS / name).is_file(), name)
            for branch in ("main", "experiments"):
                link = f"]({COLAB}/{branch}/notebooks/{name})"
                self.assertIn(link, guide)
                if branch == "main":
                    self.assertIn(link, home)

    def test_notebooks_ready_to_share(self):
        for path in NOTEBOOKS.glob("*.ipynb"):
            with self.subTest(notebook=path.name):
                data = json.loads(path.read_text(encoding="utf-8"))
                self.assertIs(data["metadata"].get("colab", {}).get("private_outputs"), True,
                              "Colab'da kaydederken hücre çıktılarını dahil etmeyin.")
                self.assertFalse("widgets" in data["metadata"], "Kaydedilmiş widget verilerini temizleyin.")
                # Hata günlüklerinde hücre içeriğini veya olası anahtarı göstermeyin.
                for index, cell in enumerate(data["cells"], 1):
                    if cell.get("outputs"):
                        self.fail(f"{index}. hücrenin çıktısını temizleyin.")
                    if re.search(r"\bhf_[A-Za-z0-9]{20,}", "".join(cell["source"])):
                        self.fail(f"{index}. hücrede olası Hugging Face anahtarı var.")

    def test_custom_model_code_requires_opt_in(self):
        data = json.loads((NOTEBOOKS / PUBLIC[0]).read_text(encoding="utf-8"))
        code = "\n".join("".join(c["source"]) for c in data["cells"] if c["cell_type"] == "code")
        defaults = re.findall(r"^KODU_INCELEDIM_VE_ONAYLIYORUM\s*=\s*(\w+)", code, re.MULTILINE)
        self.assertEqual(defaults, ["False"], "Özel kod onayını paylaşmadan önce False yapın.")

    def test_embedding_tokenizer_uses_lfs_content_hash(self):
        data = json.loads((NOTEBOOKS / PUBLIC[0]).read_text(encoding="utf-8"))
        cell = next(c for c in data["cells"] if "def kod_dogrula(" in "".join(c["source"]))
        tree = ast.parse("".join(cell["source"]))
        hashes = next(ast.literal_eval(node.value) for node in ast.walk(tree)
                      if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                      and node.targets[0].id == "beklenen")
        digest = hashes["tokenizer.json"]
        self.assertRegex(digest, r"^sha256:[0-9a-f]{64}$")
        # Sabit sürümdeki Git blob kimliği, indirilen JSON'un değil LFS işaretçisinin özetidir.
        pointer = f"version https://git-lfs.github.com/spec/v1\noid {digest}\nsize 10857680\n".encode()
        blob = hashlib.sha1(f"blob {len(pointer)}\0".encode() + pointer).hexdigest()
        self.assertEqual(blob, "f3c03b70d3b209396b15dd32ce0294ebe40b32fa")
