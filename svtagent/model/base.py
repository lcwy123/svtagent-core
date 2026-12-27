"""Model 抽象：provider 无关的一轮补全接口。

适配器实现 complete()：
- 流式时通过 on_delta（同步回调）增量吐文本；
- 返回聚合后的 ModelResponse（含原样可回传的 assistant 消息）。

内部消息格式见 types.py；provider 特定块（如 thinking 签名）用 RawBlock 原样往返。
图片的读文件/base64 也收敛在这里（load_image），适配器只做 wire 格式包装。
"""
from __future__ import annotations

import base64
import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from ..lifecycle import DiagnosticLogger
from ..tools.base import Tool
from ..types import Message, ModelResponse

_logger = DiagnosticLogger(__name__)


def _reject_constant(value: str) -> None:
    raise ValueError(f"非法 JSON 常量 {value}")


def parse_tool_arguments(raw: str | None) -> dict | None:
    """仅显式 JSON 对象有效。缺失、截断和非对象不能触发工具默认参数。"""
    if not isinstance(raw, str):
        return None
    try:
        value = json.loads(raw, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


# 流式文本回调（同步；由适配器在流式循环中调用）
TextDelta = Callable[[str], None]

# 单图大小上限（Anthropic 5MB 量级；两线共用同一保守上限）
MAX_IMAGE_BYTES = 5 * 1024 * 1024
# 解压炸弹防线（A-10）：PNG 声明的像素数在头信息里，解码（thumbnail）前即可
# 判定——1 亿像素的图全量解码实测 +900MB 内存。超限不解码，降级占位文本。
MAX_IMAGE_PIXELS = 50_000_000

_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


def image_media_type(path: str) -> str | None:
    """按扩展名推断图片 MIME；不认识的格式返回 None。"""
    return _IMAGE_MIME.get(Path(path).suffix.lower())


def load_image(path: str, max_bytes: int = MAX_IMAGE_BYTES) -> tuple[str, str] | str:
    """读图片文件 -> (media_type, base64)；读不到/不支持/超限 -> 降级占位文本。

    超过 max_bytes 时优先自动缩图（需安装 pillow）：
    长边压到 1568px（Anthropic 推荐上限）转 JPEG 逐级降质量，直到合规；
    pillow 不可用则降级占位并提示装法。降级不抛异常：图片缺失不应打断整轮补全。

    编码结果按 (path, mtime, size) 缓存：历史里的 ImageBlock 每轮补全都会
    重新发送，重读盘+重编码纯属浪费（一张 5MB 图每轮数十毫秒）。文件变化
    （mtime/size）即新键，旧键随 LRU 淘汰（上限 16 ≈ 最坏 ~100MB 内存）。
    """
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return f"[图片丢失: {path}]"
    return _load_image_encoded(str(path), st.st_mtime_ns, st.st_size, max_bytes)


@lru_cache(maxsize=16)
def _load_image_encoded(
    path: str, mtime_ns: int, size: int, max_bytes: int
) -> tuple[str, str] | str:
    """实际读盘+编码（键含文件签名，见 load_image 文档）。"""
    mime = image_media_type(path)
    if mime is None:
        return f"[不支持的图片格式: {path}]"
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        return f"[图片读取失败: {path}（{e}）]"
    if len(data) > max_bytes:
        shrunk = _downscale(data, max_bytes)
        if shrunk is None:
            return (
                f"[图片过大已省略: {path}（{len(data)} 字节 > 上限 {max_bytes}）；"
                "请减小图片，或确认已安装缩图依赖: pip install pillow"
            )
        data, mime = shrunk
    return mime, base64.b64encode(data).decode()


def _downscale(data: bytes, max_bytes: int) -> tuple[bytes, str] | None:
    """超限图片自动降采样（pillow 可选依赖）：长边 1568px 转 JPEG 逐级降质量。

    失败（无 pillow / 解码失败 / 压不进上限）返回 None，由调用方降级。
    """
    try:
        import io

        from PIL import Image
    except ImportError:
        return None
    try:
        img: Image.Image = Image.open(io.BytesIO(data))
        w, h = img.size   # 只读头信息即可得尺寸（A-10）
        if w * h > MAX_IMAGE_PIXELS:
            return None   # 解压炸弹：不进全量解码
        img.thumbnail((1568, 1568))
        if img.mode in ("RGBA", "LA", "P"):  # JPEG 无透明通道：白底合成
            background = Image.new("RGB", img.size, (255, 255, 255))
            background.paste(img.convert("RGBA"), mask=img.convert("RGBA").split()[-1])
            img = background
        elif img.mode != "RGB":
            img = img.convert("RGB")
        for quality, edge in ((85, 1568), (70, 1568), (55, 1568), (55, 784), (55, 392)):
            if edge < max(img.size):
                img.thumbnail((edge, edge))
            out = io.BytesIO()
            img.save(out, "JPEG", quality=quality)
            if out.tell() <= max_bytes:
                return out.getvalue(), "image/jpeg"
        return None
    except Exception as exc:  # Pillow 解码插件可能抛出自己的异常，保留占位文本回退。
        _logger.debug("图片缩放失败", exc_info=exc)
        return None


# 单次请求历史图片总字节预算（C-4）：ImageBlock 常驻历史每轮全量重发，
# 只有单图 5MB 上限时，多张接近上限的截图累计超 provider 请求体上限
# （Anthropic 32MB）且 token 数远够不着压缩阈值——没有任何机制会清它们。
MAX_IMAGES_BYTES_PER_REQUEST = 20_000_000
_IMAGE_OMIT = "[图片已省略：本次请求图片总量超限]"


def prune_images_over_budget(messages: list[Message], cap: int = MAX_IMAGES_BYTES_PER_REQUEST) -> int:
    """历史图片总字节超预算时，从最旧开始降级为占位文本（就地修改）。

    返回降级张数。图片文件缺失按 0 字节计（load_image 会占位）。"""
    from ..types import ImageBlock, TextBlock

    sizes: dict[int, list[tuple[int, int]]] = {}
    total = 0
    for mi, m in enumerate(messages):
        if isinstance(m.content, str):
            continue
        for bi, b in enumerate(m.content):
            if not isinstance(b, ImageBlock):
                continue
            try:
                size = Path(b.path).stat().st_size
            except OSError:
                continue  # 保留原引用，让 load_image 输出缺失提示
            total += size
            sizes.setdefault(mi, []).append((bi, size))

    pruned = 0
    for mi, images in sizes.items():
        if total <= cap:
            break
        blocks = messages[mi].blocks
        for bi, size in images:
            if total <= cap:
                break
            blocks[bi] = TextBlock(_IMAGE_OMIT)
            total -= size
            pruned += 1
        messages[mi] = replace(messages[mi], content=blocks)
    return pruned


def budgeted_messages(messages: Sequence[Message]) -> list[Message]:
    """仅替换本次请求里的超预算图片，保留会话中的原始引用。"""
    request = list(messages)
    prune_images_over_budget(request)
    return request


class Model(ABC):
    name: str = "abstract"
    # 模型声明的上下文窗口（token）；Agent 未显式传 context_limit 时以此为
    # 上下文读数上限（审查 R3-5：上限与模型脱钩会撞 provider 硬限制）
    context_window: int | None = None

    async def aclose(self) -> None:
        """释放底层资源（C-6 契约可选部分）：默认无操作；适配器按需覆写。
        可重复调用；Agent.close() 时被调用。"""

    @abstractmethod
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[Tool],
        *,
        system: str | None = None,
        on_delta: TextDelta | None = None,
        on_thinking: TextDelta | None = None,
        opts: dict | None = None,
        dynamic_system: str | None = None,
    ) -> ModelResponse:
        """执行一轮补全。tools 顺序稳定（registry 已排序），保持请求前缀稳定。

        aclose（C-6 契约，可选）：释放底层 HTTP 客户端——无参 async 方法、
        可重复调用；Agent.close() 时调用。不实现则默认无操作。

        on_thinking：推理文本（thinking/reasoning）的流式回调，适配器支持
        时实现；opts：run(model_opts=...) 透传的请求级覆盖（如
        {"thinking": "enabled", "thinking_budget": 8000} / {"reasoning_effort":
        "high"}），适配器按自家语义取键，不认识的键忽略。

        dynamic_system（可选，每轮变化）：动态系统尾段（当次时间/操作者
        身份等宿主注入上下文）。Anthropic 线作为独立文本块追加在静态
        system 块之后、不挂 cache_control（静态块独占断点，动态变化不打穿
        前缀缓存）；OpenAI-compat 线并入 system 文本尾部。旧自定义适配器
        未实现该参数时，Agent 侧按签名探测静默省略——适配器可按需补齐。
        """
