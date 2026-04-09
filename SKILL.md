---
name: anime-loop-assets-genskill
description: 从单张 anime/cartoon 角色图生成循环动画资产、透明帧、sprite sheet 或短预览视频。用于把用户上传的一张角色图转成可循环的动作资产包，适合游戏素材、透明导出和动作预览。
---

# Anime Loop Assets GenSkill

把一张二次元或卡通角色图转换成可循环的动作资产包。

## 触发示例

- `生成这张图里角色的循环动作`
- `把这个角色做成游戏透明帧`
- `给这张角色图做一个短循环动画`
- `导出这个角色的 sprite sheet 和透明 WebP`
- `turn this character image into a looping sprite animation`

## 工作流

1. 在调用任何 provider 之前，先加载 skill 目录下的 `./.env`。
2. 如果用户提供 Gemini、Kling、Doubao 或 Tinify 的密钥，把它们写入这个 skill 自己的 `./.env`，不要写到仓库根目录的 env 文件。
3. 确保本地存在 `rembg` 模型。首次运行时让 `scripts/bootstrap_assets.py` 或 `scripts/pipeline.py` 自动下载到 `assets/rembg-cache/`。
4. 使用源图、动作描述和输出目录运行 `scripts/pipeline.py`。
5. 返回 `loop.mp4`、`loop_transparent.webp`、`sprite_sheet.png`、`frames/` 和 `metadata.json`。

## 命令

安装依赖：

```bash
pip install -r requirements.txt
```

可选：预热 rembg 缓存。

```bash
python scripts/bootstrap_assets.py
```

运行完整流程：

```bash
python scripts/pipeline.py \
  --image ./input/character.png \
  --motion "wave in place, suitable for a looping sprite action" \
  --preview-bg black \
  --output-dir ./outputs/wave
```

## 默认行为

- 首帧提示词默认加上 `white background`
- 视频提示词默认加上 `fixed camera`、`in-place motion`、`single complete action cycle`
- 在启用的 provider 里最多生成四个候选视频
- 仅在 `ENABLE_GEMINI_JUDGE=true` 时使用 Gemini 做候选评估
- 在抽取循环前只做轻微速度修正
- 默认导出 `24` 帧
- 默认导出透明 `webp`、透明 `png` 帧、透明 `sprite sheet` 和预览 `mp4`
- `rembg` 的 `.onnx` 文件视为运行时缓存，不视为仓库静态资源

## 主要文件

- `scripts/bootstrap_assets.py`：下载或预热 rembg 模型缓存
- `scripts/pipeline.py`：编排完整的图到循环资产流程
- `scripts/providers.py`：Gemini、Kling、Doubao 的调用封装
- `scripts/media.py`：抽帧、去背、找循环、导出素材
- `references/model-notes.md`：模型和提示词说明

## 规则

- 优先使用仓库内置脚本，不要在外面重写 provider 调用
- 密钥保存在 `./.env`
- 不要提交 `.env`、缓存 `.onnx`、临时输出或 `__pycache__`
- 不要把 `assets/rembg-cache/*.onnx` 当作应随仓库分发的静态资产
- Doubao 视频生成保持使用 `Seedance` 系列，除非 API 合约发生变化
- 如果 Gemini 评估失败，回退到启发式排序，不中断整个流程
