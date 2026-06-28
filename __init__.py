"""ComfyUI-FlowKit — 通过 Google Flow / Nano Banana 2 生成图片的 ComfyUI 节点。
使用前需手动启动 Flow Kit 后端：cd flowkit && python -m agent.main"""

import os
import io
import zlib
import logging
from datetime import datetime

import torch
import numpy as np
import requests
from PIL import Image
from PIL.PngImagePlugin import PngInfo

logger = logging.getLogger("ComfyUI-FlowKit")

_META_MEDIA_ID = "FlowKit_media_id"
_META_PROJECT_ID = "FlowKit_project_id"
_META_HASH = "FlowKit_hash"

# 模型名 → Flow Kit 内部 API 值
IMAGE_MODELS = {
    "NANO_BANANA_2": "NARWHAL",
    "NANO_BANANA_PRO": "GEM_PIX_2",
}

# 比例 → Flow Kit API 内部值
_ASPECT_MAP = {
    "1:1 竖版": "IMAGE_ASPECT_RATIO_SQUARE",
    "3:4 竖版": "IMAGE_ASPECT_RATIO_PORTRAIT",
    "9:16 竖版": "IMAGE_ASPECT_RATIO_PORTRAIT",
    "4:3 横版": "IMAGE_ASPECT_RATIO_LANDSCAPE",
    "16:9 横版": "IMAGE_ASPECT_RATIO_LANDSCAPE",
}


# ═══════════════════════════════════════════════════════════════
#  全局配置（当前会话内共享）
# ═══════════════════════════════════════════════════════════════

_global_config = {
    "server_url": "http://127.0.0.1:8100",
    "project_id": None,
    "project_name": None,
}

# 图片缓存：media_id → (PIL Image, url)（避免重复下载）
_image_cache = {}


def _get_server(server_url):
    return server_url if server_url else _global_config["server_url"]


def _get_project_id(project_id):
    return project_id if project_id else _global_config["project_id"]


# ═══════════════════════════════════════════════════════════════
#  图片元信息工具
# ═══════════════════════════════════════════════════════════════

def _image_hash(pil_img):
    return format(zlib.crc32(np.array(pil_img).tobytes()) & 0xFFFFFFFF, '08x')


def _tensor_hash(tensor):
    if len(tensor.shape) == 4:
        tensor = tensor[0]
    return format(zlib.crc32(tensor.cpu().numpy().tobytes()) & 0xFFFFFFFF, '08x')


def _embed_metadata(pil_img, media_id, project_id, img_hash):
    meta = PngInfo()
    meta.add_text(_META_MEDIA_ID, media_id)
    meta.add_text(_META_PROJECT_ID, project_id)
    meta.add_text(_META_HASH, img_hash)
    pil_img.info[_META_MEDIA_ID] = media_id
    pil_img.info[_META_PROJECT_ID] = project_id
    pil_img.info[_META_HASH] = img_hash
    return pil_img


def _read_metadata(pil_img):
    return {
        "media_id": pil_img.info.get(_META_MEDIA_ID),
        "project_id": pil_img.info.get(_META_PROJECT_ID),
        "hash": pil_img.info.get(_META_HASH),
    }


def _tensor_to_pil(tensor):
    if len(tensor.shape) == 4:
        tensor = tensor[0]
    return Image.fromarray((tensor.cpu().numpy() * 255).astype(np.uint8))


def _pil_to_tensor(pil_img):
    return torch.from_numpy(np.array(pil_img).astype(np.float32) / 255.0).unsqueeze(0)


# ═══════════════════════════════════════════════════════════════
#  Flow Kit API 客户端
# ═══════════════════════════════════════════════════════════════

class FlowKitClient:
    def __init__(self, server_url):
        self.base = server_url.rstrip("/")

    def health(self):
        return requests.get(f"{self.base}/health", timeout=10).json()

    def list_projects(self):
        return requests.get(f"{self.base}/api/projects", timeout=10).json()

    def create_project(self, name, material="3d_pixar"):
        r = requests.post(f"{self.base}/api/projects", json={
            "name": name, "story": "", "material": material
        }, timeout=10)
        r.raise_for_status()
        return r.json()

    def find_or_create_project(self, name):
        for p in self.list_projects():
            if p.get("name") == name:
                return p
        return self.create_project(name)

    def get_project(self, project_id):
        r = requests.get(f"{self.base}/api/projects/{project_id}", timeout=10)
        r.raise_for_status()
        return r.json()

    def rename_project(self, project_id, new_name):
        r = requests.patch(f"{self.base}/api/projects/{project_id}",
                           json={"name": new_name}, timeout=10)
        r.raise_for_status()
        return r.json()

    def get_models(self):
        return requests.get(f"{self.base}/api/models", timeout=10).json()

    def set_image_model(self, model_key):
        requests.patch(f"{self.base}/api/models", json={
            "image_models": {model_key: self.get_models()["image_models"][model_key]}
        }, timeout=10).raise_for_status()

    def upload_image(self, file_path, project_id=""):
        r = requests.post(f"{self.base}/api/flow/upload-image", json={
            "file_path": file_path, "project_id": project_id
        }, timeout=30)
        r.raise_for_status()
        data = r.json()
        mid = data.get("media_id") or data.get("id")
        if not mid:
            inner = data.get("data", {})
            if isinstance(inner, dict):
                mid = inner.get("media_id") or inner.get("id")
        if not mid:
            raise RuntimeError(f"上传返回无 media_id: {data}")
        return mid

    def upload_pil_image(self, pil_img, project_id=""):
        import tempfile
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        try:
            pil_img.save(tmp, format="PNG")
            tmp.close()
            return self.upload_image(tmp.name, project_id)
        finally:
            os.unlink(tmp.name)

    def generate_image(self, prompt, project_id, character_media_ids=None,
                        aspect_ratio="IMAGE_ASPECT_RATIO_PORTRAIT",
                        image_model=None, count=1, collection_id=None):
        body = {"prompt": prompt, "project_id": project_id, "aspect_ratio": aspect_ratio,
                "count": count}
        if character_media_ids:
            body["character_media_ids"] = character_media_ids
        if image_model:
            body["image_model"] = image_model
        if collection_id:
            body["collection_id"] = collection_id
        r = requests.post(f"{self.base}/api/flow/generate-image", json=body, timeout=60)
        r.raise_for_status()
        return r.json()

    def create_collection(self, project_id, name, parent_collection_id=None):
        body = {"project_id": project_id, "name": name}
        if parent_collection_id:
            body["parent_collection_id"] = parent_collection_id
        r = requests.post(f"{self.base}/api/flow/create-collection", json=body, timeout=30)
        r.raise_for_status()
        return r.json()

    # ── 视频 API ──

    def generate_video(self, start_image_media_id, prompt, project_id, scene_id="",
                       aspect_ratio="VIDEO_ASPECT_RATIO_PORTRAIT",
                       end_image_media_id=None, user_paygate_tier="PAYGATE_TIER_TWO"):
        """图生视频 (i2v)。可选 end_image_media_id 做场景衔接。"""
        body = {
            "start_image_media_id": start_image_media_id,
            "prompt": prompt,
            "project_id": project_id,
            "scene_id": scene_id or f"scene_{int(__import__('time').time())}",
            "aspect_ratio": aspect_ratio,
            "user_paygate_tier": user_paygate_tier,
        }
        if end_image_media_id:
            body["end_image_media_id"] = end_image_media_id
        r = requests.post(f"{self.base}/api/flow/generate-video", json=body, timeout=60)
        r.raise_for_status()
        return r.json()

    def generate_video_refs(self, reference_media_ids, prompt, project_id, scene_id="",
                            aspect_ratio="VIDEO_ASPECT_RATIO_PORTRAIT",
                            user_paygate_tier="PAYGATE_TIER_TWO"):
        """参考图生视频 (r2v)。"""
        body = {
            "reference_media_ids": reference_media_ids,
            "prompt": prompt,
            "project_id": project_id,
            "scene_id": scene_id or f"scene_{int(__import__('time').time())}",
            "aspect_ratio": aspect_ratio,
            "user_paygate_tier": user_paygate_tier,
        }
        r = requests.post(f"{self.base}/api/flow/generate-video-refs", json=body, timeout=60)
        r.raise_for_status()
        return r.json()

    def upscale_video(self, media_id, scene_id="",
                      aspect_ratio="VIDEO_ASPECT_RATIO_PORTRAIT",
                      resolution="VIDEO_RESOLUTION_4K"):
        """视频超分。"""
        body = {
            "media_id": media_id,
            "scene_id": scene_id or f"scene_{int(__import__('time').time())}",
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
        }
        r = requests.post(f"{self.base}/api/flow/upscale-video", json=body, timeout=60)
        r.raise_for_status()
        return r.json()

    def upscale_image(self, media_id, aspect_ratio="IMAGE_ASPECT_RATIO_PORTRAIT"):
        """图片超分。"""
        body = {
            "media_id": media_id,
            "aspect_ratio": aspect_ratio,
        }
        r = requests.post(f"{self.base}/api/flow/upscale-image", json=body, timeout=60)
        r.raise_for_status()
        return r.json()

    def check_video_status(self, operations):
        """轮询视频生成状态。返回 {"done": bool, "result": ...} 等。"""
        r = requests.post(f"{self.base}/api/flow/check-status",
                          json={"operations": operations}, timeout=30)
        r.raise_for_status()
        return r.json()

    def get_media_url(self, media_id):
        """Get image data or URL for a media_id.

        If /api/flow/media returns image bytes directly, we cache and skip URL.
        If it returns a URL, we cache and return it.
        """
        try:
            r = requests.get(f"{self.base}/api/flow/media/{media_id}", timeout=30)
            r.raise_for_status()
            ct = r.headers.get("content-type", "")
            if "image/" in ct:
                # Got image bytes directly — cache as PIL
                pil = Image.open(io.BytesIO(r.content)).convert("RGB")
                return ("image", pil)
            # Got JSON with URL
            data = r.json()
            url = data.get("url") or data.get("output_url") or data.get("fifeUrl", "")
            if url:
                return ("url", url)
        except Exception:
            pass
        return (None, None)

    def get_image(self, media_id):
        result = self.get_media_url(media_id)
        if result[0] == "image":
            return result[1]  # Already a PIL Image
        elif result[0] == "url":
            resp = requests.get(result[1], timeout=30)
            resp.raise_for_status()
            return Image.open(io.BytesIO(resp.content)).convert("RGB")
        raise RuntimeError(f"找不到 media_id={media_id} 的图片")


def _extract_media_id(result):
    """从 generate 返回中提取单个 media_id 和可选的图片 URL。"""
    media_url = None
    media_id = None
    if not isinstance(result, dict):
        return None, None
    for key in ("media_id", "id", "image_media_id"):
        if result.get(key):
            media_id = result[key]
    # Google Flow 返回格式: media[].name = UUID, media[].image.generatedImage.fifeUrl = URL
    media_list = result.get("media")
    if isinstance(media_list, list) and media_list:
        name = media_list[0].get("name")
        if name and len(name) == 36:
            media_id = name
        # 尝试提取 fifeUrl
        gen = media_list[0].get("image", {}).get("generatedImage", {})
        fife = gen.get("fifeUrl")
        if fife:
            media_url = fife
    data = result.get("data", result.get("response", {}))
    if isinstance(data, dict):
        for key in ("media_id", "id", "image_media_id"):
            if data.get(key):
                return data[key], media_url
        ops = data.get("operations", [])
        if isinstance(ops, list):
            for op in ops:
                if isinstance(op, dict):
                    mid = op.get("media_id") or op.get("id")
                    if mid:
                        return mid, media_url
    results = result.get("results", [])
    if isinstance(results, list) and results:
        return _extract_media_id(results[0])
    return media_id, media_url


def _extract_all_media_ids(result):
    """从批量 generate 返回中提取所有 (media_id, url) 对。
    Google Flow batch 返回 media[] 数组，每项对应一张图。"""
    if not isinstance(result, dict):
        return []
    items = []
    media_list = result.get("media")
    if isinstance(media_list, list):
        for m in media_list:
            name = m.get("name")
            if not name or len(name) != 36:
                continue
            gen = m.get("image", {}).get("generatedImage", {})
            fife = gen.get("fifeUrl", "")
            items.append((name, fife))
    if items:
        return items
    # fallback: 只有一张
    mid, url = _extract_media_id(result)
    if mid:
        return [(mid, url or "")]
    return []


# ═══════════════════════════════════════════════════════════════
#  节点
# ═══════════════════════════════════════════════════════════════

class FlowKitProject:
    """创建或复用 Flow Kit 项目。在工作流开头运行一次。
    设置全局 server_url 和 project_id 供其他节点自动使用。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "project_name": ("STRING", {"default": "", "tooltip": "留空自动生成。支持变量: {date} {time} {datetime}"}),
            },
            "optional": {
                "server_url": ("STRING", {"default": "http://127.0.0.1:8100", "tooltip": "留空则用默认值"}),
                "project_id": ("STRING", {"default": "", "tooltip": "已有项目ID，留空则新建"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("project_id", "project_name")
    FUNCTION = "run"
    CATEGORY = "FlowKit"
    OUTPUT_NODE = True

    @staticmethod
    def IS_CHANGED(project_name="", server_url="", project_id=""):
        return float("inf")  # 永远不缓存，每次执行

    def run(self, project_name, server_url="", project_id=""):
        server_url = _get_server(server_url)
        client = FlowKitClient(server_url)
        try:
            client.health()
        except Exception as e:
            raise RuntimeError(f"Flow Kit 不可达 {server_url}: {e}")

        real_name = project_name

        # 解析模板变量
        now = datetime.now()
        real_name = real_name.replace("{date}", now.strftime('%Y%m%d'))
        real_name = real_name.replace("{time}", now.strftime('%H%M%S'))
        real_name = real_name.replace("{datetime}", now.strftime('%Y%m%d_%H%M%S'))

        if project_id:
            # 按 project_id 查找
            try:
                current = client.get_project(project_id)
                real_name = current.get("name", "")
                if project_name and project_name != real_name:
                    try:
                        client.rename_project(project_id, project_name)
                        real_name = project_name
                    except Exception as e:
                        logger.warning("重命名项目失败: %s", e)
            except Exception:
                raise RuntimeError(f"项目 {project_id} 不存在，请检查 project_id 或留空创建新项目")
        else:
            # project_id 为空 → 直接新建
            if not real_name:
                real_name = f"workflow_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            project = client.create_project(real_name)
            project_id = project["id"]
            real_name = project.get("name", real_name)

        _global_config["server_url"] = server_url
        _global_config["project_id"] = project_id
        _global_config["project_name"] = real_name

        # 附加时间戳确保 ComfyUI 不缓存输出
        ts = datetime.now().strftime('%H%M%S')
        return (project_id, f"{real_name} [{ts}]")


class FlowKitGenerate:
    """通过 Flow Kit 生成图片。输出图片自动嵌入 media_id 元信息。
    输入图片若无元信息则自动上传。server_url 和 project_id 自动从全局配置读取。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "chibi kawaii character"}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "参考图，留空则纯文生图"}),
                "project_id": ("STRING", {"default": "", "tooltip": "留空则用 FlowKitProject 的全局配置"}),
                "collection_id": ("STRING", {"default": "", "tooltip": "集合ID，图片会归入该集合"}),
                "ref_1": ("STRING", {"default": "", "tooltip": "参考图 media_id 1"}),
                "ref_2": ("STRING", {"default": "", "tooltip": "参考图 media_id 2"}),
                "ref_3": ("STRING", {"default": "", "tooltip": "参考图 media_id 3"}),
                "ref_4": ("STRING", {"default": "", "tooltip": "参考图 media_id 4"}),
                "model": (["NANO_BANANA_2", "NANO_BANANA_PRO"], {"default": "NANO_BANANA_2"}),
                "aspect_ratio": (list(_ASPECT_MAP.keys()), {"default": "3:4 竖版"}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647, "tooltip": "-1=随机, 其他=固定种子"}),
                "count": ("INT", {"default": 1, "min": 1, "max": 4, "tooltip": "一次生成几张图"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "media_id", "info")
    FUNCTION = "run"
    CATEGORY = "FlowKit"

    @staticmethod
    def IS_CHANGED(prompt="", project_id="", ref_1="", ref_2="", ref_3="", ref_4="",
                   image=None, model="NANO_BANANA_2", aspect_ratio="3:4 竖版",
                   seed=-1, count=1, collection_id=""):
        if seed >= 0:
            return seed  # 固定种子 → 缓存
        return float("inf")  # -1 → 每次重新生成

    def run(self, prompt, project_id="", ref_1="", ref_2="", ref_3="", ref_4="",
            image=None, model="NANO_BANANA_2", aspect_ratio="3:4 竖版",
            seed=-1, count=1, collection_id=""):
        server_url = _get_server("")
        project_id = _get_project_id(project_id)
        if not project_id:
            raise RuntimeError("未设置 project_id — 请先运行 FlowKitProject 节点")

        client = FlowKitClient(server_url)

        # 收集参考图 media_id
        character_media_ids = [r for r in (ref_1, ref_2, ref_3, ref_4) if r]

        # 如果没有 ref 但有 image 输入，自动上传
        if not character_media_ids and image is not None:
            ref_pil = _tensor_to_pil(image)
            meta = _read_metadata(ref_pil)
            tensor_h = _tensor_hash(image)

            if meta["media_id"] and meta["project_id"] == project_id and meta["hash"] == tensor_h:
                character_media_ids = [meta["media_id"]]
            else:
                media_id = client.upload_pil_image(ref_pil, project_id)
                _embed_metadata(ref_pil, media_id, project_id, tensor_h)
                character_media_ids = [media_id]

        api_ratio = _ASPECT_MAP.get(aspect_ratio, "IMAGE_ASPECT_RATIO_PORTRAIT")
        model_value = IMAGE_MODELS.get(model, model) if model else None

        try:
            result = client.generate_image(
                prompt=prompt, project_id=project_id,
                character_media_ids=character_media_ids,
                aspect_ratio=api_ratio,
                image_model=model_value,
                count=count,
                collection_id=collection_id or None,
            )
        except Exception as e:
            raise RuntimeError(f"生成失败: {e}")

        # 解析所有生成的图片
        all_media = _extract_all_media_ids(result)
        if not all_media:
            raise RuntimeError(f"返回中无 media_id: {str(result)[:500]}")

        # 下载全部图片
        tensors = []
        ids = []
        for mid, gen_url in all_media:
            try:
                if gen_url:
                    resp = requests.get(gen_url, timeout=30)
                    resp.raise_for_status()
                    gen_pil = Image.open(io.BytesIO(resp.content)).convert("RGB")
                else:
                    gen_pil = client.get_image(mid)
            except Exception as e:
                logger.warning("下载图片 %s 失败: %s，跳过", mid[:8], e)
                continue

            gen_hash = _image_hash(gen_pil)
            _embed_metadata(gen_pil, mid, project_id, gen_hash)
            _image_cache[mid] = (gen_pil, gen_url or "")
            tensors.append(_pil_to_tensor(gen_pil))
            ids.append(mid)

        if not tensors:
            raise RuntimeError("所有图片下载失败")

        # stack 成 batch tensor: [B, H, W, C]
        out_tensor = torch.cat(tensors, dim=0)
        w, h = _tensor_to_pil(tensors[0]).size
        info = f"{w}x{h} x{len(tensors)} | {', '.join(m[:8]+'...' for m in ids)}"
        return (out_tensor, "|".join(ids), info)


class FlowKitUpdateImage:
    """上传图片到 Flow Kit 并嵌入元信息。
    若图片已有有效元信息则跳过上传。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            },
            "optional": {
                "project_id": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "media_id", "info")
    FUNCTION = "run"
    CATEGORY = "FlowKit"

    @staticmethod
    def IS_CHANGED(image=None, **kwargs):
        if image is not None:
            return _tensor_hash(image)
        return float("inf")

    def run(self, image, project_id=""):
        server_url = _get_server("")
        project_id = _get_project_id(project_id)
        if not project_id:
            raise RuntimeError("未设置 project_id — 请先运行 FlowKitProject 节点")

        client = FlowKitClient(server_url)
        tensor_h = _tensor_hash(image)
        pil_img = _tensor_to_pil(image)
        meta = _read_metadata(pil_img)

        if (meta["media_id"] and meta["project_id"] == project_id
                and meta["hash"] == tensor_h):
            info = f"复用已有 media_id: {meta['media_id'][:8]}..."
            _image_cache[meta["media_id"]] = (pil_img, "")
            return (_pil_to_tensor(pil_img), meta["media_id"], info)

        media_id = client.upload_pil_image(pil_img, project_id)
        _embed_metadata(pil_img, media_id, project_id, tensor_h)
        _image_cache[media_id] = (pil_img, "")

        out_tensor = _pil_to_tensor(pil_img)
        info = f"已上传 -> {media_id[:8]}..."
        return (out_tensor, media_id, info)


class FlowKitPreview:
    """通过 media_id 从 Flow Kit 预览图片。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "media_id": ("STRING",),
            },
            "optional": {
                "project_id": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "media_id", "info")
    FUNCTION = "run"
    CATEGORY = "FlowKit"

    @staticmethod
    def IS_CHANGED(**kwargs):
        return float("inf")

    def run(self, media_id, project_id=""):
        server_url = _get_server("")
        project_id = _get_project_id(project_id) if not project_id else project_id

        # 先查缓存
        if media_id in _image_cache:
            cached_img, cached_url = _image_cache[media_id]
            if cached_img is not None:
                pil_img = cached_img
            elif cached_url:
                try:
                    resp = requests.get(cached_url, timeout=30)
                    resp.raise_for_status()
                    pil_img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                    _image_cache[media_id] = (pil_img, cached_url)
                except Exception as e:
                    raise RuntimeError(f"下载图片失败: {e}")
            else:
                raise RuntimeError(f"缓存中无图片数据: {media_id[:8]}...")
        else:
            # 不在缓存里，走 API
            client = FlowKitClient(server_url)
            try:
                pil_img = client.get_image(media_id)
            except Exception as e:
                raise RuntimeError(f"获取图片失败: {e}")
            _image_cache[media_id] = (pil_img, "")

        img_hash = _image_hash(pil_img)
        _embed_metadata(pil_img, media_id, project_id or "", img_hash)

        out_tensor = _pil_to_tensor(pil_img)
        w, h = pil_img.size
        info = f"{w}x{h} | {media_id[:8]}..."
        return (out_tensor, media_id, info)


class FlowKitCreateCollection:
    """在 Flow Kit 项目中创建集合（文件夹），用于组织生成的图片。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "新集合"}),
            },
            "optional": {
                "project_id": ("STRING", {"default": "", "tooltip": "留空则用 FlowKitProject 的全局配置"}),
                "parent_collection_id": ("STRING", {"default": "", "tooltip": "父集合ID，留空则创建顶级集合"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("collection_id", "info")
    FUNCTION = "run"
    CATEGORY = "FlowKit"

    @staticmethod
    def IS_CHANGED(name="", project_id="", parent_collection_id=""):
        return float("inf")

    def run(self, name, project_id="", parent_collection_id=""):
        server_url = _get_server("")
        project_id = _get_project_id(project_id)
        if not project_id:
            raise RuntimeError("未设置 project_id — 请先运行 FlowKitProject 节点")

        client = FlowKitClient(server_url)
        try:
            result = client.create_collection(
                project_id=project_id, name=name,
                parent_collection_id=parent_collection_id or None,
            )
        except Exception as e:
            raise RuntimeError(f"创建集合失败: {e}")

        collection_id = result.get("name")  # API 返回 name 字段即 ID
        if not collection_id:
            raise RuntimeError(f"创建集合返回无 ID: {str(result)[:300]}")

        info = f"集合: {name} | {collection_id[:8]}..."
        return (collection_id, info)


# 视频比例 → Flow Kit API 内部值
_VIDEO_ASPECT_MAP = {
    "竖版": "VIDEO_ASPECT_RATIO_PORTRAIT",
    "横版": "VIDEO_ASPECT_RATIO_LANDSCAPE",
}


class FlowKitGenerateVideo:
    """通过图片生成视频 (i2v)。视频生成是异步的，节点会轮询等待完成。
    需要 Flow Kit 后端和 Chrome 扩展同时运行。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "起始帧图片"}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
            },
            "optional": {
                "project_id": ("STRING", {"default": ""}),
                "end_image": ("IMAGE", {"tooltip": "结束帧图片（用于场景衔接，可选）"}),
                "aspect_ratio": (list(_VIDEO_ASPECT_MAP.keys()), {"default": "竖版"}),
                "user_paygate_tier": (["PAYGATE_TIER_ONE", "PAYGATE_TIER_TWO"], {"default": "PAYGATE_TIER_TWO"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_url", "media_id", "info")
    FUNCTION = "run"
    CATEGORY = "FlowKit"

    @staticmethod
    def IS_CHANGED(**kwargs):
        return float("inf")

    def run(self, image, prompt, project_id="", end_image=None,
            aspect_ratio="竖版", user_paygate_tier="PAYGATE_TIER_TWO"):
        import time as _time

        server_url = _get_server("")
        project_id = _get_project_id(project_id)
        if not project_id:
            raise RuntimeError("未设置 project_id — 请先运行 FlowKitProject 节点")

        client = FlowKitClient(server_url)

        # 上传起始帧
        start_pil = _tensor_to_pil(image)
        start_meta = _read_metadata(start_pil)
        start_hash = _tensor_hash(image)
        if start_meta["media_id"] and start_meta["project_id"] == project_id and start_meta["hash"] == start_hash:
            start_mid = start_meta["media_id"]
        else:
            start_mid = client.upload_pil_image(start_pil, project_id)

        # 上传结束帧（可选）
        end_mid = None
        if end_image is not None:
            end_pil = _tensor_to_pil(end_image)
            end_meta = _read_metadata(end_pil)
            end_hash = _tensor_hash(end_image)
            if end_meta["media_id"] and end_meta["project_id"] == project_id and end_meta["hash"] == end_hash:
                end_mid = end_meta["media_id"]
            else:
                end_mid = client.upload_pil_image(end_pil, project_id)

        api_ratio = _VIDEO_ASPECT_MAP.get(aspect_ratio, "VIDEO_ASPECT_RATIO_PORTRAIT")

        try:
            result = client.generate_video(
                start_image_media_id=start_mid,
                prompt=prompt,
                project_id=project_id,
                aspect_ratio=api_ratio,
                end_image_media_id=end_mid,
                user_paygate_tier=user_paygate_tier,
            )
        except Exception as e:
            raise RuntimeError(f"提交视频生成失败: {e}")

        # 轮询等待完成（视频生成需要 2-5 分钟）
        operations = result.get("operations") or result.get("data", {}).get("operations")
        if not operations:
            # 可能直接返回了结果
            media_id = result.get("media_id") or result.get("data", {}).get("media_id", "")
            url = result.get("url") or result.get("data", {}).get("url", "")
            return (url, media_id, f"直接返回 | {media_id[:8]}...")

        logger.info("视频生成已提交，开始轮询...")
        timeout = 600  # 10 分钟超时
        start = _time.time()
        while _time.time() - start < timeout:
            _time.sleep(15)
            try:
                status = client.check_video_status(operations)
            except Exception as e:
                logger.warning("轮询失败: %s，继续等待...", e)
                continue

            data = status.get("data", status)
            if isinstance(data, dict):
                # 检查是否完成
                if data.get("done") or data.get("status") == "COMPLETED":
                    media_id = data.get("media_id", "")
                    url = data.get("url") or data.get("output_url", "")
                    return (url, media_id, f"完成 | {media_id[:8]}...")
                # 检查是否有错误
                if data.get("error") or data.get("status") == "FAILED":
                    raise RuntimeError(f"视频生成失败: {data}")

        raise RuntimeError("视频生成超时（10分钟）")


class FlowKitUpscaleVideo:
    """视频超分到 4K。需要 Flow Kit 后端和 Chrome 扩展同时运行。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "media_id": ("STRING", {"tooltip": "要超分的视频 media_id"}),
            },
            "optional": {
                "project_id": ("STRING", {"default": ""}),
                "aspect_ratio": (list(_VIDEO_ASPECT_MAP.keys()), {"default": "竖版"}),
                "resolution": (["VIDEO_RESOLUTION_4K", "VIDEO_RESOLUTION_1080P"], {"default": "VIDEO_RESOLUTION_4K"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_url", "media_id", "info")
    FUNCTION = "run"
    CATEGORY = "FlowKit"

    @staticmethod
    def IS_CHANGED(**kwargs):
        return float("inf")

    def run(self, media_id, project_id="", aspect_ratio="竖版",
            resolution="VIDEO_RESOLUTION_4K"):
        import time as _time

        server_url = _get_server("")
        project_id = _get_project_id(project_id) if not project_id else project_id

        client = FlowKitClient(server_url)
        api_ratio = _VIDEO_ASPECT_MAP.get(aspect_ratio, "VIDEO_ASPECT_RATIO_PORTRAIT")

        try:
            result = client.upscale_video(
                media_id=media_id,
                aspect_ratio=api_ratio,
                resolution=resolution,
            )
        except Exception as e:
            raise RuntimeError(f"提交超分失败: {e}")

        operations = result.get("operations") or result.get("data", {}).get("operations")
        if not operations:
            out_mid = result.get("media_id") or result.get("data", {}).get("media_id", "")
            url = result.get("url") or result.get("data", {}).get("url", "")
            return (url, out_mid, f"直接返回 | {out_mid[:8]}...")

        logger.info("视频超分已提交，开始轮询...")
        timeout = 600
        start = _time.time()
        while _time.time() - start < timeout:
            _time.sleep(15)
            try:
                status = client.check_video_status(operations)
            except Exception as e:
                logger.warning("轮询失败: %s，继续等待...", e)
                continue

            data = status.get("data", status)
            if isinstance(data, dict):
                if data.get("done") or data.get("status") == "COMPLETED":
                    out_mid = data.get("media_id", "")
                    url = data.get("url") or data.get("output_url", "")
                    return (url, out_mid, f"完成 | {out_mid[:8]}...")
                if data.get("error") or data.get("status") == "FAILED":
                    raise RuntimeError(f"视频超分失败: {data}")

        raise RuntimeError("视频超分超时（10分钟）")


class FlowKitUpscaleImage:
    """图片超分。需要 Flow Kit 后端和 Chrome 扩展同时运行。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "要超分的图片"}),
            },
            "optional": {
                "project_id": ("STRING", {"default": ""}),
                "aspect_ratio": (list(_ASPECT_MAP.keys()), {"default": "1:1 竖版"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "media_id", "info")
    FUNCTION = "run"
    CATEGORY = "FlowKit"

    @staticmethod
    def IS_CHANGED(**kwargs):
        return float("inf")

    def run(self, image, project_id="", aspect_ratio="1:1 竖版"):
        import time as _time

        server_url = _get_server("")
        project_id = _get_project_id(project_id)
        if not project_id:
            raise RuntimeError("未设置 project_id — 请先运行 FlowKitProject 节点")

        client = FlowKitClient(server_url)

        # 上传图片获取 media_id
        pil_img = _tensor_to_pil(image)
        meta = _read_metadata(pil_img)
        img_hash = _tensor_hash(image)
        if meta["media_id"] and meta["project_id"] == project_id and meta["hash"] == img_hash:
            src_mid = meta["media_id"]
        else:
            src_mid = client.upload_pil_image(pil_img, project_id)

        api_ratio = _ASPECT_MAP.get(aspect_ratio, "IMAGE_ASPECT_RATIO_PORTRAIT")

        try:
            result = client.upscale_image(media_id=src_mid, aspect_ratio=api_ratio)
        except Exception as e:
            raise RuntimeError(f"图片超分失败: {e}")

        # 解析结果 — 可能直接返回图片或 operations
        media_id = result.get("media_id", "")
        url = result.get("url") or result.get("output_url", "")

        # 如果返回 operations，需要轮询
        operations = result.get("operations") or result.get("data", {}).get("operations")
        if operations:
            logger.info("图片超分已提交，开始轮询...")
            timeout = 300
            start = _time.time()
            while _time.time() - start < timeout:
                _time.sleep(5)
                try:
                    status = client.check_video_status(operations)
                except Exception as e:
                    logger.warning("轮询失败: %s，继续等待...", e)
                    continue
                data = status.get("data", status)
                if isinstance(data, dict):
                    if data.get("done") or data.get("status") == "COMPLETED":
                        media_id = data.get("media_id", "")
                        url = data.get("url") or data.get("output_url", "")
                        break
                    if data.get("error") or data.get("status") == "FAILED":
                        raise RuntimeError(f"图片超分失败: {data}")
            else:
                raise RuntimeError("图片超分超时（5分钟）")

        # 下载结果图片
        if url:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            out_pil = Image.open(io.BytesIO(resp.content)).convert("RGB")
        elif media_id:
            out_pil = client.get_image(media_id)
        else:
            raise RuntimeError(f"超分返回无结果: {str(result)[:300]}")

        out_hash = _image_hash(out_pil)
        _embed_metadata(out_pil, media_id or src_mid, project_id, out_hash)
        out_tensor = _pil_to_tensor(out_pil)
        w, h = out_pil.size
        info = f"{w}x{h} | {media_id[:8]}..." if media_id else f"{w}x{h}"
        return (out_tensor, media_id, info)


# ═══════════════════════════════════════════════════════════════
#  注册
# ═══════════════════════════════════════════════════════════════

NODE_CLASS_MAPPINGS = {
    "FlowKitProject": FlowKitProject,
    "FlowKitCreateCollection": FlowKitCreateCollection,
    "FlowKitGenerate": FlowKitGenerate,
    "FlowKitUpdateImage": FlowKitUpdateImage,
    "FlowKitPreview": FlowKitPreview,
    "FlowKitGenerateVideo": FlowKitGenerateVideo,
    "FlowKitUpscaleVideo": FlowKitUpscaleVideo,
    "FlowKitUpscaleImage": FlowKitUpscaleImage,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlowKitProject": "FlowKit 项目配置",
    "FlowKitCreateCollection": "FlowKit 创建集合",
    "FlowKitGenerate": "FlowKit 生成图片",
    "FlowKitUpdateImage": "FlowKit 上传图片",
    "FlowKitPreview": "FlowKit 预览图片",
    "FlowKitGenerateVideo": "FlowKit 生成视频",
    "FlowKitUpscaleVideo": "FlowKit 视频超分",
    "FlowKitUpscaleImage": "FlowKit 图片超分",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]



