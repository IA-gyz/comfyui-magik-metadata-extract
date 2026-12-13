"""Magik Metadata Extract -- standalone ComfyUI node pack.

Registered through the V3 ``comfy_entrypoint`` mechanism only. ComfyUI checks
``NODE_CLASS_MAPPINGS`` first and returns early when it is present, so this
pack deliberately defines no V1 mappings (see comfy_api loading in nodes.py).
"""

from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .magik_metadata_extract import MagikMetadataExtract

# Frontend file-picker extension (js/magik_metadata_extract.js). WEB_DIRECTORY
# is read by ComfyUI before the V1/V3 branch, so it applies to this V3-only
# pack (nodes.py: hasattr(module, "WEB_DIRECTORY")).
WEB_DIRECTORY = "./js"


class MagikMetadataExtractExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [MagikMetadataExtract]


async def comfy_entrypoint() -> MagikMetadataExtractExtension:
    return MagikMetadataExtractExtension()


__all__ = [
    "MagikMetadataExtract",
    "MagikMetadataExtractExtension",
    "comfy_entrypoint",
]
