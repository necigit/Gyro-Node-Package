# ============================================================
# Gyro_Tools 综合工具包
# 包含节点：陀螺一体化加载器 / 陀螺CLIP模块 / 陀螺LoRA堆栈 / 陀螺采样解码器 / 陀螺超级管线
# 放置路径：ComfyUI/custom_nodes/Gyro_Tools/__init__.py
# ============================================================
import torch
import os
import json
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import comfy.sd
import comfy.utils
import comfy.sample
import comfy.samplers
import comfy.model_management
import comfy.cli_args
import folder_paths
import latent_preview


# ============================================================
# 节点1：陀螺一体化加载器（UNet + VAE + CLIP + 宽高比 + 空Latent）
# ============================================================
class GyroUnifiedLoader:
    ASPECT_RATIOS = {
        "1:1 (1024x1024)": (1024, 1024),
        "4:3 (1024x768)": (1024, 768),
        "3:2 (1024x683)": (1024, 683),
        "16:9 (1920x1080)": (1920, 1080),
        "21:9 (2560x1080)": (2560, 1080),
        "3:4 (768x1024)": (768, 1024),
        "2:3 (683x1024)": (683, 1024),
        "9:16 (1080x1920)": (1080, 1920),
        "9:21 (1080x2560)": (1080, 2560),
        "SD1.5 1:1 (512x512)": (512, 512),
        "SD1.5 16:9 (768x432)": (768, 432),
        "SD1.5 9:16 (432x768)": (432, 768),
        "SDXL 1:1 (1024x1024)": (1024, 1024),
        "SDXL 16:9 (1344x768)": (1344, 768),
        "SDXL 9:16 (768x1344)": (768, 1344),
        "自定义": None,
    }

    @classmethod
    def INPUT_TYPES(s):
        unet_list = folder_paths.get_filename_list("diffusion_models")
        vae_list = folder_paths.get_filename_list("vae")
        clip_list = folder_paths.get_filename_list("text_encoders")

        unet_list.insert(0, "无")
        vae_list.insert(0, "无")
        clip_list.insert(0, "无")

        clip_types = [
            "stable_diffusion", "stable_cascade", "sd3", "stable_audio",
            "mochi", "ltxv", "pixart", "cosmos", "lumina2", "wan",
            "hidream", "chroma", "ace", "omnigen2", "qwen_image",
            "hunyuan_image", "flux2", "ovis", "longcat_image",
            "cogvideox", "lens", "pixeldit", "ideogram4", "boogu",
            "krea2", "joyimage", "mage", "minimax"
        ]

        aspect_list = list(s.ASPECT_RATIOS.keys())

        return {
            "required": {
                "unet_name": (unet_list, {"default": "无", "tooltip": "选择 UNet 模型"}),
                "vae_name": (vae_list, {"default": "无", "tooltip": "选择 VAE 模型"}),
                "clip_name": (clip_list, {"default": "无", "tooltip": "选择 CLIP 模型"}),
                "clip_type": (clip_types, {"default": "qwen_image", "tooltip": "CLIP 类型"}),
                "aspect_ratio": (aspect_list, {"default": "1:1 (1024x1024)", "tooltip": "宽高比预设，选“自定义”手动输入"}),
                "custom_width": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8, "tooltip": "自定义宽度"}),
                "custom_height": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8, "tooltip": "自定义高度"}),
            }
        }

    RETURN_TYPES = ("MODEL", "VAE", "CLIP", "INT", "INT", "LATENT")
    RETURN_NAMES = ("model", "vae", "clip", "width", "height", "latent")
    FUNCTION = "load_unified"
    CATEGORY = "gyro/loaders"

    def load_unified(self, unet_name, vae_name, clip_name, clip_type, aspect_ratio, custom_width, custom_height):
        # === 1. 解析宽高比 ===
        if aspect_ratio == "自定义":
            width = custom_width
            height = custom_height
        else:
            width, height = self.ASPECT_RATIOS.get(aspect_ratio, (1024, 1024))

        width = (width // 8) * 8
        height = (height // 8) * 8

        # === 2. 生成空 Latent ===
        latent = torch.zeros([1, 4, height // 8, width // 8], device=comfy.model_management.intermediate_device(), dtype=comfy.model_management.intermediate_dtype())
        latent_out = {"samples": latent}

        # === 3. 加载 UNet ===
        model = None
        if unet_name != "无" and unet_name.strip() != "":
            unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
            model = comfy.sd.load_diffusion_model(unet_path)
            print(f"[GyroUnifiedLoader] UNet 加载成功: {unet_name}")

        # === 4. 加载 VAE ===
        vae = None
        if vae_name != "无" and vae_name.strip() != "":
            vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
            vae_sd, vae_metadata = comfy.utils.load_torch_file(vae_path, return_metadata=True)
            vae = comfy.sd.VAE(sd=vae_sd, metadata=vae_metadata)
            print(f"[GyroUnifiedLoader] VAE 加载成功: {vae_name}")

        # === 5. 加载 CLIP ===
        clip = None
        if clip_name != "无" and clip_name.strip() != "":
            clip_path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
            clip_type_enum = getattr(comfy.sd.CLIPType, clip_type.upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)
            clip = comfy.sd.load_clip(
                ckpt_paths=[clip_path],
                embedding_directory=folder_paths.get_folder_paths("embeddings"),
                clip_type=clip_type_enum
            )
            print(f"[GyroUnifiedLoader] CLIP 加载成功: {clip_name} (类型: {clip_type})")

        print(f"[GyroUnifiedLoader] 输出尺寸: {width}x{height}, Latent 已生成")
        return (model, vae, clip, width, height, latent_out)


# ============================================================
# 节点2：陀螺CLIP模块（双路文本编码）
# ============================================================
class GyroCLIPModule:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "clip": ("CLIP",),
                "quality_text": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                "lora_trigger_text": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                "positive_body_text": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                "negative_text": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "STRING", "STRING")
    RETURN_NAMES = ("positive", "negative", "merged_positive_text", "negative_text")
    FUNCTION = "encode"
    CATEGORY = "gyro/conditioning"

    def encode(self, clip, quality_text, lora_trigger_text, positive_body_text, negative_text):
        pos_parts = []
        for part in (quality_text, lora_trigger_text, positive_body_text):
            if part.strip():
                pos_parts.append(part)
        merged_positive = ", ".join(pos_parts)
        merged_negative = negative_text

        if clip is None:
            raise RuntimeError("CLIP输入无效，请检查接线")

        tokens_pos = clip.tokenize(merged_positive)
        cond_pos = clip.encode_from_tokens_scheduled(tokens_pos)

        tokens_neg = clip.tokenize(merged_negative)
        cond_neg = clip.encode_from_tokens_scheduled(tokens_neg)

        return (cond_pos, cond_neg, merged_positive, merged_negative)


# ============================================================
# 节点3：陀螺LoRA堆栈（10槽批量加载）
# ============================================================
class GyroLoraStacker:
    MAX_LORA_SLOTS = 10

    @classmethod
    def INPUT_TYPES(cls):
        lora_files = folder_paths.get_filename_list("loras")
        lora_files.insert(0, "无")

        optional_params = {}
        for i in range(1, cls.MAX_LORA_SLOTS + 1):
            optional_params[f"lora_{i}_name"] = (lora_files, {"default": "无"})
            optional_params[f"lora_{i}_strength"] = (
                "FLOAT",
                {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01}
            )

        return {
            "required": {
                "model": ("MODEL",),
            },
            "optional": optional_params
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply_loras"
    CATEGORY = "gyro/loaders"

    def apply_loras(self, model, **kwargs):
        for i in range(1, self.MAX_LORA_SLOTS + 1):
            name = kwargs.get(f"lora_{i}_name", "").strip()
            strength = kwargs.get(f"lora_{i}_strength", 0.0)

            if name in ("无", "") or abs(strength) < 1e-6:
                continue

            lora_path = folder_paths.get_full_path("loras", name)
            if lora_path is None:
                print(f"[GyroLoraStacker] 警告: 未找到LoRA文件 '{name}', 已跳过")
                continue

            try:
                lora_weight = comfy.utils.load_torch_file(lora_path, safe_load=True)
                model, _ = comfy.sd.load_lora_for_models(
                    model, None, lora_weight, strength, strength
                )
                print(f"[GyroLoraStacker] 成功加载: {name} | 强度: {strength}")
            except Exception as e:
                print(f"[GyroLoraStacker] 加载LoRA '{name}' 出错: {e}, 已跳过")

        return (model,)


# ============================================================
# 节点4：陀螺采样解码器（KSampler + 可选 VAE 解码）
# ============================================================
class GyroSamplerDecoder:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "扩散模型"}),
                "positive": ("CONDITIONING", {"tooltip": "正向条件"}),
                "negative": ("CONDITIONING", {"tooltip": "负向条件"}),
                "latent": ("LATENT", {"tooltip": "输入潜空间"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step": 0.1}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "decode_mode": (["启用解码（输出图像）", "仅输出潜空间（不解码）"], {"default": "启用解码（输出图像）"}),
            },
            "optional": {
                "vae": ("VAE", {"tooltip": "VAE 模型（解码时必需）"}),
            }
        }

    RETURN_TYPES = ("LATENT", "IMAGE")
    RETURN_NAMES = ("latent", "image")
    FUNCTION = "sample_decode"
    CATEGORY = "gyro/sampling"

    def sample_decode(self, model, positive, negative, latent, seed, steps, cfg, sampler_name, scheduler, denoise, decode_mode, vae=None):
        # === 1. 执行 KSampler 采样 ===
        latent_image = latent["samples"]
        latent_image = comfy.sample.fix_empty_latent_channels(model, latent_image)

        batch_inds = latent.get("batch_index", None)
        noise = comfy.sample.prepare_noise(latent_image, seed, batch_inds)

        noise_mask = latent.get("noise_mask", None)

        callback = latent_preview.prepare_callback(model, steps)
        disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED

        samples = comfy.sample.sample(
            model, noise, steps, cfg, sampler_name, scheduler,
            positive, negative, latent_image,
            denoise=denoise,
            noise_mask=noise_mask,
            callback=callback,
            disable_pbar=disable_pbar,
            seed=seed
        )

        out_latent = latent.copy()
        out_latent["samples"] = samples

        # === 2. 根据 decode_mode 决定是否解码 ===
        image = None
        if decode_mode == "启用解码（输出图像）":
            if vae is None:
                print("[GyroSamplerDecoder] 警告: 解码模式已启用但未接入 VAE，将跳过解码，仅输出潜空间")
            else:
                try:
                    if samples.is_nested:
                        samples = samples.unbind()[0]
                    decoded = vae.decode(samples)
                    if len(decoded.shape) == 5:
                        decoded = decoded.reshape(-1, decoded.shape[-3], decoded.shape[-2], decoded.shape[-1])
                    image = decoded
                    print(f"[GyroSamplerDecoder] VAE 解码完成，输出图像尺寸: {image.shape}")
                except Exception as e:
                    print(f"[GyroSamplerDecoder] VAE 解码失败: {e}，仅输出潜空间")
                    image = None
        else:
            print("[GyroSamplerDecoder] 解码已跳过，仅输出潜空间")

        return (out_latent, image)


# ============================================================
# 节点5：陀螺超级管线（一体化实验节点）
# 缝合：加载器 + LoRA堆栈 + CLIP编码 + 采样解码 + 保存图像
# ============================================================
class GyroMegaPipeline:
    ASPECT_RATIOS = {
        "1:1 (1024x1024)": (1024, 1024),
        "4:3 (1024x768)": (1024, 768),
        "3:2 (1024x683)": (1024, 683),
        "16:9 (1920x1080)": (1920, 1080),
        "21:9 (2560x1080)": (2560, 1080),
        "3:4 (768x1024)": (768, 1024),
        "2:3 (683x1024)": (683, 1024),
        "9:16 (1080x1920)": (1080, 1920),
        "9:21 (1080x2560)": (1080, 2560),
        "SD1.5 1:1 (512x512)": (512, 512),
        "SD1.5 16:9 (768x432)": (768, 432),
        "SD1.5 9:16 (432x768)": (432, 768),
        "SDXL 1:1 (1024x1024)": (1024, 1024),
        "SDXL 16:9 (1344x768)": (1344, 768),
        "SDXL 9:16 (768x1344)": (768, 1344),
        "自定义": None,
    }

    @classmethod
    def INPUT_TYPES(s):
        unet_list = folder_paths.get_filename_list("diffusion_models")
        vae_list = folder_paths.get_filename_list("vae")
        clip_list = folder_paths.get_filename_list("text_encoders")
        lora_list = folder_paths.get_filename_list("loras")

        unet_list.insert(0, "无")
        vae_list.insert(0, "无")
        clip_list.insert(0, "无")
        lora_list.insert(0, "无")

        clip_types = [
            "stable_diffusion", "stable_cascade", "sd3", "stable_audio",
            "mochi", "ltxv", "pixart", "cosmos", "lumina2", "wan",
            "hidream", "chroma", "ace", "omnigen2", "qwen_image",
            "hunyuan_image", "flux2", "ovis", "longcat_image",
            "cogvideox", "lens", "pixeldit", "ideogram4", "boogu",
            "krea2", "joyimage", "mage", "minimax"
        ]

        aspect_list = list(s.ASPECT_RATIOS.keys())

        lora_params = {}
        for i in range(1, 11):
            lora_params[f"lora_{i}_name"] = (lora_list, {"default": "无"})
            lora_params[f"lora_{i}_strength"] = ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01})

        return {
            "required": {
                # ===== 模型区 =====
                "unet_name": (unet_list, {"default": "无"}),
                "vae_name": (vae_list, {"default": "无"}),
                "clip_name": (clip_list, {"default": "无"}),
                "clip_type": (clip_types, {"default": "qwen_image"}),
                "aspect_ratio": (aspect_list, {"default": "1:1 (1024x1024)"}),
                "custom_width": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
                "custom_height": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
                # ===== LoRA区 =====
                **lora_params,
                # ===== 文本区 =====
                "quality_text": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                "lora_trigger_text": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                "positive_body_text": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                "negative_text": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                # ===== 采样区 =====
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step": 0.1}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "decode_mode": (["启用解码（输出图像）", "仅输出潜空间（不解码）"], {"default": "启用解码（输出图像）"}),
                # ===== 保存区 =====
                "filename_prefix": ("STRING", {"default": "ComfyUI"}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            }
        }

    RETURN_TYPES = ("IMAGE", "LATENT")
    RETURN_NAMES = ("image", "latent")
    FUNCTION = "run_pipeline"
    CATEGORY = "gyro/experimental"
    OUTPUT_NODE = True

    def run_pipeline(self, unet_name, vae_name, clip_name, clip_type, aspect_ratio,
                     custom_width, custom_height,
                     quality_text, lora_trigger_text, positive_body_text, negative_text,
                     seed, steps, cfg, sampler_name, scheduler, denoise, decode_mode,
                     filename_prefix, prompt=None, extra_pnginfo=None, **kwargs):

        # ============================================================
        # 第1阶段：解析尺寸 + 生成空 Latent
        # ============================================================
        if aspect_ratio == "自定义":
            width = custom_width
            height = custom_height
        else:
            width, height = self.ASPECT_RATIOS.get(aspect_ratio, (1024, 1024))
        width = (width // 8) * 8
        height = (height // 8) * 8

        latent = torch.zeros([1, 4, height // 8, width // 8],
                             device=comfy.model_management.intermediate_device(),
                             dtype=comfy.model_management.intermediate_dtype())
        latent_input = {"samples": latent}

        # ============================================================
        # 第2阶段：加载模型
        # ============================================================
        model = None
        if unet_name != "无" and unet_name.strip() != "":
            unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
            model = comfy.sd.load_diffusion_model(unet_path)
            print(f"[MegaPipeline] UNet 加载: {unet_name}")

        vae = None
        if vae_name != "无" and vae_name.strip() != "":
            vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
            vae_sd, vae_metadata = comfy.utils.load_torch_file(vae_path, return_metadata=True)
            vae = comfy.sd.VAE(sd=vae_sd, metadata=vae_metadata)
            print(f"[MegaPipeline] VAE 加载: {vae_name}")

        clip = None
        if clip_name != "无" and clip_name.strip() != "":
            clip_path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
            clip_type_enum = getattr(comfy.sd.CLIPType, clip_type.upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)
            clip = comfy.sd.load_clip(
                ckpt_paths=[clip_path],
                embedding_directory=folder_paths.get_folder_paths("embeddings"),
                clip_type=clip_type_enum
            )
            print(f"[MegaPipeline] CLIP 加载: {clip_name} ({clip_type})")

        if model is None:
            raise RuntimeError("未加载任何 UNet 模型，无法继续")

        # ============================================================
        # 第3阶段：应用 LoRA
        # ============================================================
        for i in range(1, 11):
            name = kwargs.get(f"lora_{i}_name", "").strip()
            strength = kwargs.get(f"lora_{i}_strength", 0.0)
            if name in ("无", "") or abs(strength) < 1e-6:
                continue
            lora_path = folder_paths.get_full_path("loras", name)
            if lora_path is None:
                print(f"[MegaPipeline] 警告: 未找到 LoRA '{name}'，跳过")
                continue
            try:
                lora_weight = comfy.utils.load_torch_file(lora_path, safe_load=True)
                model, _ = comfy.sd.load_lora_for_models(model, None, lora_weight, strength, strength)
                print(f"[MegaPipeline] LoRA 加载: {name} (强度 {strength})")
            except Exception as e:
                print(f"[MegaPipeline] LoRA '{name}' 加载失败: {e}")

        # ============================================================
        # 第4阶段：CLIP 文本编码
        # ============================================================
        if clip is None:
            raise RuntimeError("未加载 CLIP 模型，无法编码提示词")

        pos_parts = []
        for part in (quality_text, lora_trigger_text, positive_body_text):
            if part.strip():
                pos_parts.append(part)
        merged_positive = ", ".join(pos_parts)
        merged_negative = negative_text

        tokens_pos = clip.tokenize(merged_positive)
        cond_pos = clip.encode_from_tokens_scheduled(tokens_pos)

        tokens_neg = clip.tokenize(merged_negative)
        cond_neg = clip.encode_from_tokens_scheduled(tokens_neg)

        print(f"[MegaPipeline] 正面提示: {merged_positive[:50]}...")

        # ============================================================
        # 第5阶段：KSampler 采样
        # ============================================================
        latent_image = latent_input["samples"]
        latent_image = comfy.sample.fix_empty_latent_channels(model, latent_image)

        batch_inds = latent_input.get("batch_index", None)
        noise = comfy.sample.prepare_noise(latent_image, seed, batch_inds)
        noise_mask = latent_input.get("noise_mask", None)

        callback = latent_preview.prepare_callback(model, steps)
        disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED

        samples = comfy.sample.sample(
            model, noise, steps, cfg, sampler_name, scheduler,
            cond_pos, cond_neg, latent_image,
            denoise=denoise,
            noise_mask=noise_mask,
            callback=callback,
            disable_pbar=disable_pbar,
            seed=seed
        )

        out_latent = latent_input.copy()
        out_latent["samples"] = samples

        # ============================================================
        # 第6阶段：解码（可选）
        # ============================================================
        image = None
        if decode_mode == "启用解码（输出图像）":
            if vae is None:
                print("[MegaPipeline] 警告: 解码模式已启用但无 VAE，跳过解码")
            else:
                try:
                    if samples.is_nested:
                        samples = samples.unbind()[0]
                    decoded = vae.decode(samples)
                    if len(decoded.shape) == 5:
                        decoded = decoded.reshape(-1, decoded.shape[-3], decoded.shape[-2], decoded.shape[-1])
                    image = decoded
                    print(f"[MegaPipeline] VAE 解码完成，图像尺寸: {image.shape}")
                except Exception as e:
                    print(f"[MegaPipeline] 解码失败: {e}，跳过")
                    image = None

        # ============================================================
        # 第7阶段：保存图像
        # ============================================================
        if image is not None:
            output_dir = folder_paths.get_output_directory()
            full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
                filename_prefix, output_dir, image.shape[2], image.shape[1]
            )

            results = []
            for batch_number, img_tensor in enumerate(image):
                i = 255. * img_tensor.cpu().numpy()
                pil_img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))

                metadata = None
                if not comfy.cli_args.args.disable_metadata:
                    metadata = PngInfo()
                    if prompt is not None:
                        metadata.add_text("prompt", json.dumps(prompt))
                    if extra_pnginfo is not None:
                        for x in extra_pnginfo:
                            metadata.add_text(x, json.dumps(extra_pnginfo[x]))

                filename_with_batch = filename.replace("%batch_num%", str(batch_number))
                file = f"{filename_with_batch}_{counter:05}_.png"
                pil_img.save(os.path.join(full_output_folder, file), pnginfo=metadata, compress_level=4)
                results.append({"filename": file, "subfolder": subfolder, "type": "output"})
                counter += 1

            print(f"[MegaPipeline] 图像已保存: {results[0]['filename']}")
            return {"ui": {"images": results}, "result": (image, out_latent)}
        else:
            return {"result": (None, out_latent)}

# ============================================================
# 节点6：陀螺超级管线 (Checkpoint版) 
# 专为 CheckpointLoaderSimple 逻辑设计，直接加载 .safetensors 大模型
# ============================================================
class GyroMegaPipelineCkpt:
    ASPECT_RATIOS = {
        "1:1 (1024x1024)": (1024, 1024),
        "4:3 (1024x768)": (1024, 768),
        "3:2 (1024x683)": (1024, 683),
        "16:9 (1920x1080)": (1920, 1080),
        "21:9 (2560x1080)": (2560, 1080),
        "3:4 (768x1024)": (768, 1024),
        "2:3 (683x1024)": (683, 1024),
        "9:16 (1080x1920)": (1080, 1920),
        "9:21 (1080x2560)": (1080, 2560),
        "SD1.5 1:1 (512x512)": (512, 512),
        "SD1.5 16:9 (768x432)": (768, 432),
        "SD1.5 9:16 (432x768)": (432, 768),
        "SDXL 1:1 (1024x1024)": (1024, 1024),
        "SDXL 16:9 (1344x768)": (1344, 768),
        "SDXL 9:16 (768x1344)": (768, 1344),
        "自定义": None,
    }

    @classmethod
    def INPUT_TYPES(s):
        # ===== 1. 获取 Checkpoint 列表（和 CheckpointLoaderSimple 完全一致） =====
        ckpt_list = folder_paths.get_filename_list("checkpoints")
        ckpt_list.insert(0, "无")

        # ===== 2. 获取 LoRA 列表 =====
        lora_list = folder_paths.get_filename_list("loras")
        lora_list.insert(0, "无")

        aspect_list = list(s.ASPECT_RATIOS.keys())

        # ===== 3. 生成 10 槽 LoRA 参数 =====
        lora_params = {}
        for i in range(1, 11):
            lora_params[f"lora_{i}_name"] = (lora_list, {"default": "无"})
            lora_params[f"lora_{i}_strength"] = ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01})

        return {
            "required": {
                # ===== 模型区（只有一个 Checkpoint 文件选择） =====
                "ckpt_name": (ckpt_list, {"default": "无", "tooltip": "选择完整的大模型文件（如 .safetensors）"}),
                "aspect_ratio": (aspect_list, {"default": "1:1 (1024x1024)"}),
                "custom_width": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
                "custom_height": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
                # ===== LoRA区 =====
                **lora_params,
                # ===== 文本区 =====
                "quality_text": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                "lora_trigger_text": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                "positive_body_text": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                "negative_text": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                # ===== 采样区 =====
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step": 0.1}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "decode_mode": (["启用解码（输出图像）", "仅输出潜空间（不解码）"], {"default": "启用解码（输出图像）"}),
                # ===== 保存区 =====
                "filename_prefix": ("STRING", {"default": "ComfyUI"}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            }
        }

    RETURN_TYPES = ("IMAGE", "LATENT")
    RETURN_NAMES = ("image", "latent")
    FUNCTION = "run_pipeline"
    CATEGORY = "gyro/experimental"
    OUTPUT_NODE = True

    def run_pipeline(self, ckpt_name, aspect_ratio, custom_width, custom_height,
                     quality_text, lora_trigger_text, positive_body_text, negative_text,
                     seed, steps, cfg, sampler_name, scheduler, denoise, decode_mode,
                     filename_prefix, prompt=None, extra_pnginfo=None, **kwargs):

        # ============================================================
        # 第1阶段：解析尺寸 + 生成空 Latent
        # ============================================================
        if aspect_ratio == "自定义":
            width = custom_width
            height = custom_height
        else:
            width, height = self.ASPECT_RATIOS.get(aspect_ratio, (1024, 1024))
        width = (width // 8) * 8
        height = (height // 8) * 8

        latent = torch.zeros([1, 4, height // 8, width // 8],
                             device=comfy.model_management.intermediate_device(),
                             dtype=comfy.model_management.intermediate_dtype())
        latent_input = {"samples": latent}

        # ============================================================
        # 第2阶段：加载 Checkpoint（完全复制 CheckpointLoaderSimple 逻辑）
        # ============================================================
        if ckpt_name == "无" or ckpt_name.strip() == "":
            raise RuntimeError("[MegaPipelineCkpt] 请选择一个有效的 Checkpoint 模型文件")

        ckpt_path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
        print(f"[MegaPipelineCkpt] 正在加载 Checkpoint: {ckpt_name}")

        # 官方加载函数，自动识别 SD1.5 / SDXL / SD3 等架构
        out = comfy.sd.load_checkpoint_guess_config(
            ckpt_path,
            output_vae=True,
            output_clip=True,
            embedding_directory=folder_paths.get_folder_paths("embeddings")
        )
        model, clip, vae = out[0], out[1], out[2]
        print(f"[MegaPipelineCkpt] Checkpoint 加载成功 (MODEL, CLIP, VAE 已就绪)")

        # ============================================================
        # 第3阶段：应用 LoRA
        # ============================================================
        for i in range(1, 11):
            name = kwargs.get(f"lora_{i}_name", "").strip()
            strength = kwargs.get(f"lora_{i}_strength", 0.0)
            if name in ("无", "") or abs(strength) < 1e-6:
                continue
            lora_path = folder_paths.get_full_path("loras", name)
            if lora_path is None:
                print(f"[MegaPipelineCkpt] 警告: 未找到 LoRA '{name}'，跳过")
                continue
            try:
                lora_weight = comfy.utils.load_torch_file(lora_path, safe_load=True)
                model, _ = comfy.sd.load_lora_for_models(model, None, lora_weight, strength, strength)
                print(f"[MegaPipelineCkpt] LoRA 加载: {name} (强度 {strength})")
            except Exception as e:
                print(f"[MegaPipelineCkpt] LoRA '{name}' 加载失败: {e}")

        # ============================================================
        # 第4阶段：CLIP 文本编码
        # ============================================================
        if clip is None:
            raise RuntimeError("[MegaPipelineCkpt] 未加载 CLIP 模型，无法编码提示词")

        pos_parts = []
        for part in (quality_text, lora_trigger_text, positive_body_text):
            if part.strip():
                pos_parts.append(part)
        merged_positive = ", ".join(pos_parts)
        merged_negative = negative_text

        tokens_pos = clip.tokenize(merged_positive)
        cond_pos = clip.encode_from_tokens_scheduled(tokens_pos)

        tokens_neg = clip.tokenize(merged_negative)
        cond_neg = clip.encode_from_tokens_scheduled(tokens_neg)

        print(f"[MegaPipelineCkpt] 正面提示: {merged_positive[:50]}...")

        # ============================================================
        # 第5阶段：KSampler 采样
        # ============================================================
        latent_image = latent_input["samples"]
        latent_image = comfy.sample.fix_empty_latent_channels(model, latent_image)

        batch_inds = latent_input.get("batch_index", None)
        noise = comfy.sample.prepare_noise(latent_image, seed, batch_inds)
        noise_mask = latent_input.get("noise_mask", None)

        callback = latent_preview.prepare_callback(model, steps)
        disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED

        samples = comfy.sample.sample(
            model, noise, steps, cfg, sampler_name, scheduler,
            cond_pos, cond_neg, latent_image,
            denoise=denoise,
            noise_mask=noise_mask,
            callback=callback,
            disable_pbar=disable_pbar,
            seed=seed
        )

        out_latent = latent_input.copy()
        out_latent["samples"] = samples

        # ============================================================
        # 第6阶段：解码（可选）
        # ============================================================
        image = None
        if decode_mode == "启用解码（输出图像）":
            if vae is None:
                print("[MegaPipelineCkpt] 警告: 解码模式已启用但无 VAE，跳过解码")
            else:
                try:
                    if samples.is_nested:
                        samples = samples.unbind()[0]
                    decoded = vae.decode(samples)
                    if len(decoded.shape) == 5:
                        decoded = decoded.reshape(-1, decoded.shape[-3], decoded.shape[-2], decoded.shape[-1])
                    image = decoded
                    print(f"[MegaPipelineCkpt] VAE 解码完成，图像尺寸: {image.shape}")
                except Exception as e:
                    print(f"[MegaPipelineCkpt] 解码失败: {e}，跳过")
                    image = None

        # ============================================================
        # 第7阶段：保存图像
        # ============================================================
        if image is not None:
            output_dir = folder_paths.get_output_directory()
            full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
                filename_prefix, output_dir, image.shape[2], image.shape[1]
            )

            results = []
            for batch_number, img_tensor in enumerate(image):
                i = 255. * img_tensor.cpu().numpy()
                pil_img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))

                metadata = None
                if not comfy.cli_args.args.disable_metadata:
                    metadata = PngInfo()
                    if prompt is not None:
                        metadata.add_text("prompt", json.dumps(prompt))
                    if extra_pnginfo is not None:
                        for x in extra_pnginfo:
                            metadata.add_text(x, json.dumps(extra_pnginfo[x]))

                filename_with_batch = filename.replace("%batch_num%", str(batch_number))
                file = f"{filename_with_batch}_{counter:05}_.png"
                pil_img.save(os.path.join(full_output_folder, file), pnginfo=metadata, compress_level=4)
                results.append({"filename": file, "subfolder": subfolder, "type": "output"})
                counter += 1

            print(f"[MegaPipelineCkpt] 图像已保存: {results[0]['filename']}")
            return {"ui": {"images": results}, "result": (image, out_latent)}
        else:
            return {"result": (None, out_latent)}

# ============================================================
# 节点统一注册
# ============================================================
NODE_CLASS_MAPPINGS = {
    "GyroUnifiedLoader": GyroUnifiedLoader,
    "GyroCLIPModule": GyroCLIPModule,
    "GyroLoraStacker": GyroLoraStacker,
    "GyroSamplerDecoder": GyroSamplerDecoder,
    "GyroMegaPipeline": GyroMegaPipeline,
    "GyroMegaPipelineCkpt": GyroMegaPipelineCkpt, 
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GyroUnifiedLoader": "陀螺一体化加载器",
    "GyroCLIPModule": "陀螺CLIP模块",
    "GyroLoraStacker": "陀螺LoRA堆栈",
    "GyroSamplerDecoder": "陀螺采样解码器",
    "GyroMegaPipeline": "陀螺超级管线 (实验)",
    "GyroMegaPipelineCkpt": "陀螺超级管线 (Checkpoint版)",
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']