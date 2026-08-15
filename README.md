# Gyro Node Package · 陀螺节点包

> **Gyro Tools** — 一个为 ComfyUI 打造的高集成自定义节点工具包
> **Gyro Tools** — A highly-integrated custom node toolkit for ComfyUI

本包将「模型加载 → LoRA 堆栈 → CLIP 编码 → 采样 → 解码 → 保存图像」的完整工作流压缩为少量节点，大幅减少画布连线与节点数量，尤其适合快速出图与工作流精简。**所有节点均基于 ComfyUI 官方节点的实现逻辑封装**，与官方节点完全兼容、可无缝混用（详见下文「基于官方节点实现」）。

This pack compresses the full workflow of "model loading → LoRA stack → CLIP encoding → sampling → decoding → image saving" into a handful of nodes, drastically reducing canvas wiring and node count — ideal for quick generation and workflow decluttering. **Every node is built on the official ComfyUI node implementations**, fully compatible and seamlessly mixable with stock nodes (see "Based on Official Nodes" below).

---

## 🖼️ 效果图 / Preview

![效果图 / Preview](assets/preview.jpg)

---

## 📦 包含节点 / Included Nodes

| 节点 / Node | 中文名 / CN | 英文名 / EN | 分类 / Category | 说明 / Description |
|---|---|---|---|---|
| `GyroUnifiedLoader` | 陀螺一体化加载器 | Unified Loader | `gyro/loaders` | 一键加载 UNet + VAE + CLIP，内置宽高比预设并生成空 Latent |
| `GyroCLIPModule` | 陀螺CLIP模块 | CLIP Module | `gyro/conditioning` | 双路文本编码：三段正向提示自动合并 + 负向提示编码 |
| `GyroLoraStacker` | 陀螺LoRA堆栈 | LoRA Stacker | `gyro/loaders` | 10 槽批量 LoRA 加载，每槽独立选择模型与强度 |
| `GyroSamplerDecoder` | 陀螺采样解码器 | Sampler Decoder | `gyro/sampling` | KSampler 采样 + 可选 VAE 解码，一步出图 |
| `GyroMegaPipeline` | 陀螺超级管线（实验） | Mega Pipeline (Experimental) | `gyro/experimental` | 一体化实验节点：加载→LoRA→编码→采样→解码→保存 |
| `GyroMegaPipelineCkpt` | 陀螺超级管线（Checkpoint版） | Mega Pipeline (Checkpoint) | `gyro/experimental` | 基于 Checkpoint 的一体化节点，逻辑同 `CheckpointLoaderSimple` |

---

## 🧩 基于官方节点实现 / Based on Official Nodes

本包的每个节点都**基于 ComfyUI 官方节点的实现逻辑封装**：直接复用官方的模型加载、采样、文本编码、图像保存等底层函数（如 `load_checkpoint_guess_config`、`comfy.sample.sample`、`vae.decode`、`get_save_image_path`），**零第三方依赖**。因此节点行为与官方节点完全一致，可与官方节点在同一个工作流中无缝混用，并随 ComfyUI 升级保持兼容。

Every node in this pack is **wrapped around the official ComfyUI node implementations**: it directly reuses the official low-level functions for model loading, sampling, text encoding and image saving (e.g. `load_checkpoint_guess_config`, `comfy.sample.sample`, `vae.decode`, `get_save_image_path`), with **zero third-party dependencies**. Node behavior is therefore identical to stock nodes — they mix seamlessly in the same workflow and stay compatible as ComfyUI evolves.

| 陀螺节点 / Gyro Node | 对应的官方节点逻辑 / Based on Official Nodes |
|---|---|
| `GyroUnifiedLoader` | `UNETLoader` + `VAELoader` + `CLIPLoader` + `EmptyLatentImage` |
| `GyroCLIPModule` | `CLIPTextEncode`（正向合并编码 + 负向编码） |
| `GyroLoraStacker` | `LoraLoader` × 10 |
| `GyroSamplerDecoder` | `KSampler` + `VAEDecode` |
| `GyroMegaPipeline` | 上述节点逻辑的缝合 + `SaveImage`（含 prompt 元数据） |
| `GyroMegaPipelineCkpt` | `CheckpointLoaderSimple` + `LoraLoader`×10 + `CLIPTextEncode` + `KSampler` + `VAEDecode` + `SaveImage` |

---

### 1. GyroUnifiedLoader · 陀螺一体化加载器（Unified Loader）

一个节点完成原先 4~5 个节点的活：同时加载 **UNet / VAE / CLIP**，内置 **16 种宽高比预设**（覆盖 1:1、4:3、3:2、16:9、21:9、竖构图以及 SD1.5 / SDXL 常用尺寸），并直接生成对应的**空 Latent**。

One node replaces 4~5 stock nodes: loads **UNet / VAE / CLIP** at once, ships **16 aspect-ratio presets** (1:1, 4:3, 3:2, 16:9, 21:9, portrait ratios, plus common SD1.5 / SDXL sizes), and directly produces the matching **empty Latent**.

- 每个模型均可单独选择「无」跳过加载（Allows skipping any model with "None"）
- 支持 27 种 CLIP 类型（`stable_diffusion` / `sd3` / `flux2` / `qwen_image` / `wan` / `ltxv` / `mochi` …）
- 宽高自动对齐到 8 的倍数（Dimensions auto-aligned to multiples of 8）
- 输出：`model, vae, clip, width, height, latent`

### 2. GyroCLIPModule · 陀螺CLIP模块（CLIP Module）

双路文本编码模块。将「**质量词** + **LoRA 触发词** + **主体描述**」三段正向提示按顺序自动合并（逗号分隔）后编码，负向提示独立编码。

A dual-channel text encoder. Automatically merges three positive prompt segments — "**quality** + **LoRA trigger** + **body**" — in order (comma-joined) and encodes them; the negative prompt is encoded independently.

- 支持 `dynamicPrompts` 通配符语法（Supports `dynamicPrompts` wildcards）
- 输出：`positive, negative`（CONDITIONING）+ 合并后的文本（STRING）

### 3. GyroLoraStacker · 陀螺LoRA堆栈（LoRA Stacker）

**10 槽**批量 LoRA 加载器，每个槽位可独立选择 LoRA 文件与强度（-2.0 ~ 2.0，步进 0.01）。

A **10-slot** batch LoRA loader; each slot independently picks a LoRA file and strength (-2.0 ~ 2.0, step 0.01).

- 自动跳过未选择或强度为 0 的槽位（Skips empty / zero-strength slots automatically）
- 单个 LoRA 加载失败自动跳过，不影响其余槽位（A failed LoRA is skipped without breaking the rest）
- 输出：`model`

### 4. GyroSamplerDecoder · 陀螺采样解码器（Sampler Decoder）

内置完整 **KSampler** 采样逻辑（seed / steps / cfg / sampler / scheduler / denoise 全参数可调）+ **可选 VAE 解码**，从潜空间一步到图像。

Bundles a full **KSampler** (seed / steps / cfg / sampler / scheduler / denoise fully configurable) plus **optional VAE decode** — from latent to image in one step.

- `decode_mode`：`启用解码（输出图像）` 或 `仅输出潜空间（不解码）`
- 未接 VAE 时自动降级为仅输出潜空间（Falls back to latent-only when no VAE is connected）
- 输出：`latent, image`

### 5. GyroMegaPipeline · 陀螺超级管线（Mega Pipeline，实验）

**一体化实验节点**：缝合「模型加载 → LoRA 堆栈 → CLIP 编码 → 采样 → 解码 → 保存图像」全流程，一个节点即可完成从模型到成图的完整生成，并自动保存带 **prompt 元数据**的 PNG。

**All-in-one experimental node**: stitches "model loading → LoRA stack → CLIP encoding → sampling → decoding → image saving" end-to-end. A single node runs the entire generation and auto-saves PNGs with **prompt metadata**.

- 分离式加载 UNet / VAE / CLIP（Separate UNet / VAE / CLIP loading）
- 内置 10 槽 LoRA 与 16 种宽高比预设（Built-in 10-slot LoRA + 16 aspect presets）
- `OUTPUT_NODE`，直接输出到图像面板（Outputs directly to the image panel）
- 输出：`image, latent`

### 6. GyroMegaPipelineCkpt · 陀螺超级管线（Checkpoint版）

逻辑与官方 `CheckpointLoaderSimple` 完全一致：直接选择 **.safetensors 完整大模型**文件，自动识别 **SD1.5 / SDXL / SD3** 等架构并加载 MODEL / CLIP / VAE，其余流程与超级管线相同。

Follows the exact logic of the official `CheckpointLoaderSimple`: pick a full **.safetensors checkpoint** file and it auto-detects **SD1.5 / SDXL / SD3** architectures, loading MODEL / CLIP / VAE — the rest of the pipeline is identical to the Mega Pipeline.

- 只需一个模型文件即可跑通全流程（A single model file runs the whole pipeline）
- 输出：`image, latent`

---

## ✨ 功能特性 / Features

- ✅ **极简画布**：6 个节点覆盖「加载 → LoRA → 编码 → 采样 → 解码 → 保存」全链路，大幅减少连线
- ✅ **宽高比预设**：16 种常用比例一键选择，或自定义宽高（64 ~ 8192，步进 8）
- ✅ **LoRA 批量加载**：10 槽并行堆叠，独立强度控制
- ✅ **提示词分段管理**：质量词 / LoRA 触发词 / 主体描述分栏输入，自动合并编码
- ✅ **双模式采样**：采样后可选择解码出图或仅输出潜空间
- ✅ **实验一体化节点**：一条管线直接出图 + 自动保存带元数据的 PNG
- ✅ **基于官方节点实现**：复用官方加载/采样/编码函数，与官方节点完全兼容、可混用

- ✅ **Minimal canvas**: 6 nodes cover the whole "load → LoRA → encode → sample → decode → save" chain
- ✅ **Aspect presets**: 16 common ratios, or custom sizes (64–8192, step 8)
- ✅ **Batch LoRA**: 10-slot stacking with independent strength control
- ✅ **Segmented prompts**: quality / LoRA-trigger / body text in separate fields, auto-merged
- ✅ **Dual sampling mode**: decode to image or latent-only output
- ✅ **Experimental mega pipeline**: one node generates and auto-saves metadata-rich PNGs
- ✅ **Built on official nodes**: reuses official load/sample/encode functions — fully compatible and mixable with stock nodes

---

## 🚀 安装 / Installation

**方法一：Git 克隆（推荐）** / Method 1: Git clone (recommended)

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/necigit/Gyro-Node-Package.git Gyro_Tools
```

**方法二：手动下载** / Method 2: Manual download

将本仓库下载并解压到 `ComfyUI/custom_nodes/Gyro_Tools/` 目录（确保 `__init__.py` 位于 `Gyro_Tools/__init__.py`）。

Download and extract this repo to `ComfyUI/custom_nodes/Gyro_Tools/` (make sure `__init__.py` sits at `Gyro_Tools/__init__.py`).

> 安装后**重启 ComfyUI**。 / **Restart ComfyUI** after installation.

### 环境要求 / Requirements

- [ComfyUI](https://github.com/comfyanonymous/ComfyUI)（最新版本）
- Python 3.10+
- 依赖（均随 ComfyUI 自带，无需额外安装）：`torch`、`numpy`、`Pillow`、`comfy` 内部模块
- 对应模型文件请放入 ComfyUI 的标准模型目录：
  - UNet → `models/diffusion_models/`
  - VAE → `models/vae/`
  - CLIP → `models/text_encoders/`
  - LoRA → `models/loras/`
  - Checkpoint → `models/checkpoints/`

- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) (latest)
- Python 3.10+
- Dependencies (all bundled with ComfyUI, nothing extra to install): `torch`, `numpy`, `Pillow`, ComfyUI internal modules
- Place model files in ComfyUI's standard directories:
  - UNet → `models/diffusion_models/`
  - VAE → `models/vae/`
  - CLIP → `models/text_encoders/`
  - LoRA → `models/loras/`
  - Checkpoint → `models/checkpoints/`

---

## 🎨 使用方法 / Usage

1. 在 ComfyUI 节点菜单中搜索 **`gyro`**（或中文名 **`陀螺`**）即可找到全部节点；
2. 快速出图：`GyroMegaPipelineCkpt` → 选一个 Checkpoint → 填入提示词 → 点击生成；
3. 自由拼装：用 `GyroUnifiedLoader` + `GyroLoraStacker` + `GyroCLIPModule` + `GyroSamplerDecoder` 搭建更灵活的管线；
4. 提示词三段式写法示例（Prompt writing example）：

```
quality_text（质量词）: masterpiece, best quality, ultra-detailed, 8k
lora_trigger_text（LoRA触发词）: <lora:my_style:0.8>
positive_body_text（主体描述）: a beautiful girl, blue eyes, cinematic lighting
negative_text（负向提示）: lowres, bad anatomy, blurry, watermark
```

1. Search **`gyro`** (or **`陀螺`**) in the ComfyUI node menu to find all nodes;
2. Quick generation: `GyroMegaPipelineCkpt` → pick a checkpoint → fill in prompts → Generate;
3. Free-form assembly: `GyroUnifiedLoader` + `GyroLoraStacker` + `GyroCLIPModule` + `GyroSamplerDecoder` for a more flexible pipeline;
4. See the three-part prompt example above.

---

## 🗂️ 项目结构 / Project Structure

```
Gyro-Node-Package/
├── __init__.py        # 全部节点定义与注册 / All node definitions & registration
├── README.md          # 本文件 / This file
└── pyproject.toml     # 包元数据 / Package metadata
```

节点分类 / Node categories：`gyro/loaders` · `gyro/conditioning` · `gyro/sampling` · `gyro/experimental`

---

## ⚠️ 免责声明 / Disclaimer

- `GyroMegaPipeline` 标记为 **实验（experimental）** 节点，属于一体化缝合方案，遇到复杂需求时建议使用拆分节点组合；
- 使用本包产生的图像与内容，请遵守相关法律法规与模型许可协议；
- 本项目仅提供技术实现，不承担任何使用后果。

- `GyroMegaPipeline` is marked **experimental** — for complex needs, prefer the modular node combination;
- Please comply with applicable laws and model licenses when using generated content;
- This project provides technical implementation only and assumes no liability for usage outcomes.

---

## 📄 License / 许可证

MIT License（详见仓库 LICENSE 文件，如未提供则以仓库说明为准）。

MIT License (see the repo LICENSE file if provided; otherwise the repository README governs).

---

**Made with ❤️ by necigit** · 欢迎 Star / Issues / PR
