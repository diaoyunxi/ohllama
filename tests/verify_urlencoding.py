#!/usr/bin/env python3
"""ohllama 搜索 query 编码回归校验（静态 + 等价逻辑对照，无需 Rust 工具链）。

背景：hf.rs 的 urlencoding() 手写 4 条 replace 链，只覆盖 `% 空 & +`；
'#' '?' '=' '/' 等会直接改变 URL 结构（fragment / 额外参数 / 路径），
用户在 GUI 搜索框输入 "C#" 或 "what?" 会得到错误结果却不报错。

用法：python3 tests/verify_urlencoding.py [hf.rs]
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "src/hf.rs"
CI = ROOT / ".github/workflows/ci.yml"
code = SRC.read_text(encoding="utf-8")


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("OK:", msg)


def fn_body(name):
    """按花括号配平截取 Rust 函数体。"""
    m = re.search(r"fn " + re.escape(name) + r"\s*\(", code)
    assert m, f"未找到函数 {name}"
    start = code.find("{", m.end())
    assert start != -1
    depth = 0
    for i in range(start, len(code)):
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if depth == 0:
                return code[start + 1:i]
    raise AssertionError(f"函数 {name} 花括号不配平")


def legacy_encoding(s):
    """修复前 hf.rs 里手写 replace 链的等价复现。"""
    return (s.replace("%", "%25")
             .replace(" ", "%20")
             .replace("&", "%26")
             .replace("+", "%2B"))


def form_encode(s):
    """url::form_urlencoded::byte_serialize 的等价复现（ASCII 口径）。"""
    out = []
    for b in s.encode("utf-8"):
        c = chr(b)
        if b < 128 and (c.isalnum() or c in "*-._"):
            out.append(c)
        elif c == " ":
            out.append("+")
        else:
            out.append("%%%02X" % b)
    return "".join(out)


# 1) 问题复现：手写链确实会漏掉会破坏 URL 结构的字符
cases = {
    "C#": "C%23",
    "what?": "what%3F",
    "a=b": "a%3Db",
    "a/b": "a%2Fb",
    "a&b": "a%26b",
    "x+y": "x%2By",
    "100%": "100%25",
    "中文 模型": "%E4%B8%AD%E6%96%87+%E6%A8%A1%E5%9E%8B",
}
leaked = [(q, legacy_encoding(q)) for q in cases
          if any(ch in legacy_encoding(q) for ch in "#?=/")]
check(bool(leaked), "修复前的手写编码链确实会泄漏 # ? = / 等保留字符")
for q, got in leaked:
    print("  legacy:", repr(q), "->", repr(got), "期望", repr(form_encode(q)))

# 2) 修复：必须改用 url crate 的 form_urlencoded（url 已在 Cargo.toml 依赖里）
body = fn_body("urlencoding")
check("url::form_urlencoded::byte_serialize" in body or
      "form_urlencoded::byte_serialize" in body,
      "urlencoding 必须使用 form_urlencoded::byte_serialize 做完整编码")
check(".replace(" not in body, "urlencoding 不能再依赖手写 replace 链")

# 3) Rust 单元测试覆盖上述用例（CI 的 cargo test --bin ohllama 会执行）
tests = code[code.find("#[cfg(test)]"):] if "#[cfg(test)]" in code else ""
check("urlencoding" in tests, "单元测试模块必须覆盖 urlencoding")
for q, want in cases.items():
    if q == "中文 模型":
        continue  # 非 ASCII 期望值较长，单独断言关键字
    check(f'urlencoding("{q}")' in tests and f'"{want}"' in tests,
          f"单元测试覆盖 {q!r} -> {want!r}")
check("%E4%B8%AD%E6%96%87" in tests, "单元测试覆盖非 ASCII 查询")

# 4) CI 必须真的运行单元测试，且不能用 continue-on-error 吞掉
ci = CI.read_text(encoding="utf-8")
check("cargo test --bin ohllama" in ci, "CI 必须运行含该单测的 cargo test")
check("continue-on-error" not in ci, "CI 不得用 continue-on-error 吞掉失败")

print("PASS: 搜索 query 编码回归校验全部通过")
