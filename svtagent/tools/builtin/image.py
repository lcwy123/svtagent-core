"""图片工具：read_image——把本地图片读入对话（多模态，模型直接看到图）。"""
from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

from ...model.base import MAX_IMAGE_BYTES, image_media_type
from ..base import Tool, ToolError, ToolResult, tool
from .fs import _resolve, resolve_inside


def read_image_tool(workdir: Path, *, confine_reads: bool = False) -> Tool:
    @tool(
        name="read_image",
        parallel_safe=True,
        risk="read_only",
        description="读取图片文件（png/jpeg/gif/webp），让模型直接看到图片内容。截图、图表、照片等视觉信息都用它。",
    )
    async def read_image(path: str) -> ToolResult:
        """读取图片文件供模型查看。

        Args:
            path: 图片路径（相对路径基于工作目录；支持 png/jpeg/gif/webp）。
        """
        fp = resolve_inside(workdir, path) if confine_reads else _resolve(workdir, path)
        if not fp.is_file():
            raise ToolError(f"文件不存在: {path}")
        if image_media_type(str(fp)) is None:
            raise ToolError(f"不支持的图片格式: {path}（支持 png/jpeg/gif/webp）")
        size = fp.stat().st_size
        note = ""
        if size > MAX_IMAGE_BYTES:
            if find_spec("PIL") is None:
                raise ToolError(
                    f"图片过大: {path}（{size} 字节 > 上限 {MAX_IMAGE_BYTES}）；"
                    "安装 pillow 可自动缩图: pip install pillow"
                )
            note = f"（原图超 {MAX_IMAGE_BYTES} 字节，发送时将自动缩图）"
        return ToolResult(
            call_id="",
            content=f"[已读入图片: {fp.name}（{size} 字节）{note}]",
            images=[str(fp)],
        )

    return read_image
