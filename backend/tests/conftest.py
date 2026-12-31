"""测试环境隔离。

**必须在任何 src 模块被导入之前生效**，所以这里直接改 os.environ，
而不是用 fixture——fixture 跑在收集之后，那时 get_settings() 可能已经缓存过了。

为什么需要这层：`get_settings()` 会读项目根的 `.env`，而开发者的 `.env` 里
可能配着真实的第三方凭证。本项目就踩过：`.env` 里设了 `DOC_PARSER=mineru-api`
之后，`load_document()` 在测试里会把测试 PDF **真的上传到 mineru.net**——
既烧额度，又让单测依赖网络，还可能把内容发到外部。

测试要的是可复现和离线，所以一律钉死到不出网的 provider。要测在线分支，
就在用例里显式注入假后端（见 test_doc_parser.py 的 FakeRequests）。
"""

from __future__ import annotations

import os

# 出网/重依赖的 provider 一律关掉。放在模块顶层执行 = 早于所有 src 导入。
_ISOLATED = {
    "DOC_PARSER": "builtin",     # 绝不走 MinerU 本地 CLI 或在线 API
    "MINERU_API_TOKEN": "",      # 即便开发者 .env 里有，也不带进测试
    "OCR_PROVIDER": "off",       # OCR 用例自己注入假引擎，不依赖真模型
    "LANGFUSE_ENABLED": "false",
    "REDIS_URL": "",             # 会话走本地内存
    "AUTH_MODE": "off",
    # .env 里有 DashScope key 时，config 会把向量自动切到云端、重排的 auto
    # 也会选云端——之前这里漏了向量，pytest 一直在联网算 embedding
    "EMBEDDING_PROVIDER": "hash",
    "RERANK_PROVIDER": "lexical",
    # 公司模板只在开发者本地（带 logo，不随代码分发）；渲染用例要测的是内置版式，
    # 模板分支由 test_ppt_template 显式传 template= 测
    "PPT_TEMPLATE": "",
}
for _key, _value in _ISOLATED.items():
    os.environ[_key] = _value
