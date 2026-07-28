# Blender Agent

面向个人与小团队的 Blender 多 Agent 建模工作台。

核心目标：

- 使用 Planner、Blender Code Expert、Visual Critic 三类专家协作。
- 通过 Hook 约束规划、工具调用、渲染、修正和回滚。
- 用 SceneSpec、RecipeSpec、EvalSpec 保存可复用知识。
- 将稳定 Recipe 按需发布为几何节点组、Operator 或 Blender 插件。
- 保持轻量：本地 Python 进程、SQLite/文件存储和 Blender MCP 即可运行。

## 项目结构

```text
blender-agent/
├─ pyproject.toml
├─ docs/
│  └─ architecture.md
├─ recipes/
│  └─ procedural-building.yaml
├─ src/blender_agent/
│  ├─ agents/          # 专家 Agent 接口
│  ├─ api/             # 可选的本地 FastAPI 入口
│  ├─ hooks/           # 建模流程约束与生命周期 Hook
│  ├─ models/          # SceneSpec / RecipeSpec / EvalSpec
│  ├─ storage/         # Recipe 与运行记录存储
│  ├─ tools/           # Blender MCP/bpy 工具边界
│  └─ workflow/        # 轻量状态机和编排器
└─ tests/
```

## 运行闭环

```text
UserBrief
  → Planner / SceneSpec
  → Blender Code Expert / ActionPlan
  → Blender MCP
  → deterministic checks
  → RenderBundle
  → Visual Critic / CritiqueReport
  → FixPlan
  → 最多三轮修正
  → Recipe 沉淀或可选插件发布
```

Agent 之间通过结构化 artifact 交接，不依赖自由聊天记录维持场景状态。

## 快速开始

前置条件：Blender 已打开并启用 blender-mcp addon 的 socket（默认 `localhost:9876`）。

```powershell
cd blender-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env          # 填入模型 API key

blender-agent health            # 检查 Blender 连接、模型配置和 Skill
blender-agent serve             # 启动 Web 工作台 → http://127.0.0.1:8787
blender-agent recipes           # 列出可用 Recipe
blender-agent run "建一个 2 米的立方体，摄影棚三点布光" --max-iterations 3
```

## Web 工作台

```powershell
blender-agent serve
# 浏览器打开 http://127.0.0.1:8787
```

页面能力：

- 输入建模目标并提交任务
- 实时查看状态（规划 / 建模 / 验证 / 渲染 / 评测 / 修正）
- 查看最终评分、渲染图、评测问题
- 按 Tool / Skill / Hook 筛选每个任务的执行时间线
- 启动时自动加载历史任务（`outputs/*/run_record.json` + `activity.json`）

产出在 `outputs/<run_id>/`：`.blend` checkpoint、渲染图、`run_record.json`、`activity.json`。

## 配置

- `config.yaml` — 模型选择、Blender 连接、渲染参数、迭代/评分阈值、自定义 Hook
- `.env` — API key 及环境变量覆盖（前缀 `BLENDER_AGENT_`，`__` 表示嵌套）
- `skills/*.md` — 文本知识，按关键词自动注入 Planner/CodeExpert 提示词
- `recipes/*.yaml` — 结构化建模流程，成功 3 次自动晋升 verified

## 可用工具（受控 Blender tools）

| 工具 | 作用 | 主要参数 |
|---|---|---|
| `create_primitive` | 创建基础网格 | `object_id`, `kind`=`cube/sphere/cylinder/plane/cone/torus/monkey/suzanne`, `size`/`radius`, `location` |
| `create_block` | 同 create_primitive（建筑体块别名） | 同上，可用 `width/depth/height` |
| `set_transform` | 位移/旋转/缩放 | `target`, `location`, `rotation`, `scale` |
| `assign_material` | Principled BSDF 材质 | `target`, `base_color`, `metallic`, `roughness` |
| `add_modifier` | 添加修改器 | `target`, `kind`（或 `type`）, `name`, `options` |
| `delete_object` | 删除物体 | `target` |
| `setup_camera` | 创建/对准相机 | `location`, `look_at`, `lens` |
| `setup_three_point_lighting` | 三点布光 | `energy`, `size` |
| `set_world_background` | 世界背景色 | `color`, `strength` |
| `setup_instance_on_points` | 几何节点：在网格顶点实例化物体 | `target`, `instance`, `scale`, `align_to_normal` |
| `run_arbitrary_python` | 任意 bpy（需审批） | `code`, `requires_approval=true` |

## 交叉验证机制

每轮先做确定性检查（对象存在性、尺寸、材质、相机、灯光，见
`src/blender_agent/verify/deterministic.py`），全部通过才渲染并交给视觉模型评分；
两条腿都达标才算成功。修正回合改善不足时自动回滚到上一个 checkpoint。

## 测试

```powershell
pytest                          # 单测 + 假网关端到端闭环
python scripts\smoke_gateway.py # 需要 Blender 在线的真实连接冒烟测试
```
