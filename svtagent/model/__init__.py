"""按协议选择模型适配器，CLI 和 Python 共用同一组配置。"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .anthropic import AnthropicModel
    from .openai_compat import OpenAICompatModel

APIS = ("responses", "chat", "messages")


def create_model(
    *,
    api: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    **options,
) -> OpenAICompatModel | AnthropicModel:
    """显式参数优先，缺省项读取 SVTAGENT_API、SVTAGENT_BASE_URL、SVTAGENT_MODEL 和 SVTAGENT_API_KEY。

    base_url 是协议根地址，SDK 会追加请求路径。options 传给所选协议的适配器。
    """
    def setting(name: str, value: str | None) -> str:
        key = f"SVTAGENT_{name}"
        return (os.getenv(key, "") if value is None else value).strip()

    api = setting("API", api)
    base_url = setting("BASE_URL", base_url)
    model = setting("MODEL", model)
    api_key = setting("API_KEY", api_key)
    missing = [f"SVTAGENT_{name}" for name, value in (
        ("API", api), ("BASE_URL", base_url), ("MODEL", model), ("API_KEY", api_key),
    ) if not value]
    if missing:
        raise ValueError(f"请先配置 {'、'.join(missing)}。未发送模型请求。")
    match api:
        case "messages":
            from .anthropic import AnthropicModel

            return AnthropicModel(model, base_url=base_url, api_key=api_key, **options)
        case "responses" | "chat" as protocol:
            from .openai_compat import OpenAICompatModel

            return OpenAICompatModel(model, api=protocol, base_url=base_url, api_key=api_key, **options)
    raise ValueError(f"SVTAGENT_API 必须是 {'、'.join(APIS)} 之一。")
