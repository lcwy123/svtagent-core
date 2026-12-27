# 参与开发

请先阅读[社区行为准则](CODE_OF_CONDUCT.md)。报告问题时选择缺陷或功能模板，提交修改时在拉取请求中记录验证范围。

在 [svtagent-core](https://github.com/lcwy123/svtagent-core) 的 Git 检出根目录使用 Python 3.11 或以上版本及 uv。依赖安装完成后可离线运行以下检查。

```bash
uv sync --locked
uv run --locked python examples/approval.py
uv run --locked python -m pytest tests -q
uv run --locked python -m svtagent.evals examples/evals
```

CI 在 Python 3.13 上对内核、示例和测试同时执行 Ruff 默认规则及 E9/F 规则。两次检查均禁用行内忽略。格式门禁覆盖公共数据类型。mypy 使用 Pydantic 插件，检查完整内核、测试和示例，包括未标注函数体。首次运行需要下载对应版本的工具。

```bash
uvx ruff@0.17.8 check --ignore-noqa svtagent examples tests
uvx ruff@0.17.8 check --ignore-noqa --select E9,F svtagent examples tests
uvx ruff@0.17.8 format --check --line-length 100 svtagent/types.py
uv run --locked --with mypy==1.19.1 python -m mypy
```

源码发行包不包含开发锁文件。若仅有源码包，请用 README 中的 pip 安装步骤。

普通问题请提交到 [Issues](https://github.com/lcwy123/svtagent-core/issues)。提交前请说明使用场景、兼容性影响和验证结果。为行为变化增加可重复的测试，优先使用 FakeModel。修改公开接口时同步更新文档与变更记录。不要提交模型密钥、运行日志和个人数据。

安全问题请参阅[私密报告指引](SECURITY.md)。项目按 [Apache License 2.0](LICENSE) 接受贡献。
