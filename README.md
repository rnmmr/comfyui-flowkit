# ComfyUI-FlowKit

[ComfyUI](https://github.com/comfyanonymous/ComfyUI) custom nodes for AI image generation via Google Flow / Nano Banana 2, powered by [Flow Kit](https://github.com/crisng95/flowkit).

## Prerequisites

1. **Flow Kit backend** must be running locally:
   ```bash
   cd flowkit
   python -m agent.main
   ```
2. **Chrome extension** installed and connected (see [flowkit/README.md](flowkit/README.md))
3. Verify: `curl http://127.0.0.1:8100/health` → `{"extension_connected": true}`

## Install

### ComfyUI Manager
Search `ComfyUI-FlowKit` and install.

### Manual
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/crisng95/comfyui-flowkit.git
cd comfyui-flowkit
pip install -r requirements.txt  # or: pip install requests Pillow numpy
```

## Nodes

| Node | Description |
|------|-------------|
| **FlowKit 项目配置** | Create/reuse project, sets global server & project config |
| **FlowKit 创建集合** | Create image collection (folder) within a project |
| **FlowKit 生成图片** | Text-to-image with optional reference images, model & ratio selection |
| **FlowKit 上传图片** | Upload local image to Flow Kit with metadata embedding |
| **FlowKit 预览图片** | Preview image by `media_id` |

## Usage

1. Add **FlowKit 项目配置** node — set project name (supports `{date}`, `{time}`, `{datetime}` variables)
2. Add **FlowKit 生成图片** node — write prompt, optionally connect reference image
3. Connect output to ComfyUI's Save Image or Preview Image node

## Architecture

This package is a thin ComfyUI wrapper around the [Flow Kit](flowkit/) system. All heavy lifting (API calls, database, Chrome extension communication) happens in the upstream `flowkit/` module.

```
comfyui-flowkit/
├── __init__.py      ← ComfyUI nodes (single file)
├── pyproject.toml   ← Package metadata
└── flowkit/         ← Upstream Flow Kit (DO NOT edit directly)
```

## License

MIT
