# Anime Loop Assets GenSkill

这是一个把单张二次元 / 卡通角色图转换成循环动画资产的 Codex skill。它会先用 Gemini 生成更适合做动作的首帧，再调用 Kling 和 / 或 Doubao 生成候选动作视频，之后用 `rembg/isnet-anime` 去背、抽取稳定循环区间，并导出适合游戏或预览使用的透明素材。

## 适用场景

当你想把一张角色图做成下面这些结果时，使用这个 skill：

- 循环待机、走路、跳跃、挥手、跳舞等动作
- 游戏可用的透明 PNG 帧序列
- 透明 WebP 动画
- `sprite_sheet.png`
- 预览用 `loop.mp4`

## 仓库结构

- `SKILL.md`：给 Codex 使用的技能说明
- `agents/openai.yaml`：技能的 UI 元数据
- `scripts/pipeline.py`：完整流程入口
- `scripts/providers.py`：Gemini、Kling、Doubao 的封装
- `scripts/media.py`：抽帧、去背、找循环、导出素材
- `scripts/bootstrap_assets.py`：预热 rembg 模型缓存
- `references/model-notes.md`：模型和提示词说明

## 环境要求

- Python 3.11+
- `ffmpeg` 已加入 `PATH`
- 至少配置一个可用的视频生成 provider

安装依赖：

```bash
pip install -r requirements.txt
```

## 环境变量

把 `.env.example` 复制为当前 skill 目录下的 `.env`，然后填入你要启用的 API key。

注意：

- 密钥只放在这个 skill 自己的 `.env`
- 不要把 `.env` 提交到仓库
- `rembg` 模型会在运行时自动下载到缓存目录，不需要提交

示例：

```bash
copy .env.example .env
```

## 用法

可选：先预热 rembg 缓存。

```bash
python scripts/bootstrap_assets.py
```

运行完整流程：

```bash
python scripts/pipeline.py ^
  --image .\input\character.png ^
  --motion "wave in place, suitable for a looping sprite action" ^
  --preview-bg black ^
  --output-dir .\outputs\wave
```

常见动作描述例如：

- `gentle in-place walking cycle`
- `cute in-place jump loop`
- `cute in-place dance loop`
- `wave in place, suitable for a looping sprite action`

## 输出结果

流程默认会导出：

- `frames/`：透明 PNG 帧序列
- `sprite_sheet.png`：透明 sprite sheet
- `loop_transparent.webp`：透明动画预览
- `loop.mp4`：非透明预览视频
- `metadata.json`：provider、评分、速度修正、循环区间等信息

## 示例结果

走路循环示例：

![走路循环示例](./images/loop_transparent.webp)

跳跃循环示例：

![跳跃循环示例](./images/result_jump_example.webp)

## 说明

- 首帧提示词默认会强调 `white background`
- 视频提示词默认会强调固定机位、原地动作、单次完整动作循环
- Gemini 评估关闭或失败时，会回退到启发式排序
- Doubao 视频模型按 `Seedance` 系列处理，不应误写为 `Seedream`

## 许可证

MIT，见 [LICENSE](./LICENSE)。
