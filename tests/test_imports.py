"""改名漂移检查：`from models.tipbag import X` 里的 X 必须真的存在。

`TIP` → `TIPBag` 那次改名漏了 `common.make_model` 的 import，
直到服务器上跑评测才炸出来（ImportError）。本地没有 torch，跑不了真导入，
所以这里用 AST 静态核对：谁从被改名的模块里 import 了什么、那些名字在不在。
"""

import ast
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]

# 被改名过的模块 → 文件
RENAMED = {
    "models.tipbag": ROOT / "models" / "tipbag.py",
    "data.tipbag_data": ROOT / "data" / "tipbag_data.py",
    "tipbag_eval": ROOT / "tipbag_eval.py",
    "eval_metrics": ROOT / "eval_metrics.py",
}


def defined_names(path):
    """模块顶层的类、函数与常量赋值名。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return names


def imports_from(path):
    """该文件里所有的 `from <module> import <names>`，返回 (module, name, lineno)。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in RENAMED:
            for alias in node.names:
                yield node.module, alias.name, node.lineno


class RenameDriftTest(unittest.TestCase):
    def test_imported_names_exist(self):
        problems = []
        for path in sorted(ROOT.rglob("*.py")):
            for module, name, lineno in imports_from(path):
                if name == "*":
                    continue
                if name not in defined_names(RENAMED[module]):
                    problems.append(
                        f"{path.relative_to(ROOT)}:{lineno} 从 {module} 取了不存在的 {name}"
                    )
        self.assertEqual(problems, [], "改名后 import 没跟上：\n" + "\n".join(problems))

    def test_old_class_names_are_gone(self):
        tipbag = defined_names(RENAMED["models.tipbag"])
        self.assertIn("TIPBag", tipbag)
        self.assertNotIn("TIP", tipbag)
        data = defined_names(RENAMED["data.tipbag_data"])
        self.assertIn("TIPBagDataset", data)
        self.assertNotIn("DVMBagDataset", data)

    def test_make_model_builds_the_only_framework(self):
        source = (ROOT / "common.py").read_text(encoding="utf-8")
        self.assertIn("from models.tipbag import TIPBag", source)
        self.assertNotIn("import TIP\n", source)


class CrossEvalIsAllowed(unittest.TestCase):
    """一表一图训练 + 整袋评测是 C vs D 那组对照，不能被档位校验拦掉。"""

    def test_evaluate_notes_instead_of_quitting(self):
        source = (ROOT / "evaluate.py").read_text(encoding="utf-8")
        self.assertIn("sample_binding(trained_sample, cfg", source)
        self.assertNotIn("p.error(mismatch)", source)

    def test_image_ablation_flag_exists(self):
        """没有这个开关，就答不了"这个字段是看图补的还是看连续字段补的"。"""
        source = (ROOT / "evaluate.py").read_text(encoding="utf-8")
        self.assertIn('"--image"', source)
        self.assertIn('ev["image"] = a.image', source)


if __name__ == "__main__":
    unittest.main()
