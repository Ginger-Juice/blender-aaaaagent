# Architecture

## 设计原则

1. 只使用一个轻量 Orchestrator，不让多个框架同时管理状态。
2. Blender 场景只有一个写入者；专家 Agent 通过结构化计划协作。
3. Hook 承担硬规则，提示词只承担推理和专业判断。
4. SceneSpec 描述结果，RecipeSpec 描述过程，EvalSpec 描述完成标准。
5. Recipe 是主要复用资产，插件只是经过验证后的可选发布格式。

## 组件

### Planner Agent

把 UserBrief 转换为 SceneSpec，不生成 Blender Python。

### Blender Code Expert

负责 ActionPlan、FixPlan、`bpy`、几何节点和插件生成。默认只能调用受控工具；
任意代码执行必须进入隔离 Blender Worker 并经过审批。

### Visual Critic

读取 RenderBundle 和 EvalSpec，生成带证据、置信度和目标对象的
CritiqueReport，不直接写 Blender 场景。

### Orchestrator

负责状态转换、最大迭代次数、停止条件、失败回滚和 Agent 路由。
当前使用普通 Python 状态机；只有在流程需要复杂分支、持久恢复或并行后再评估 LangGraph。

### Hook Registry

首批 Hook：

- `before_plan`：检查需求完整性。
- `after_plan`：校验计划和高风险操作。
- `before_tool_call` / `after_tool_call`：参数、安全和场景差异检查。
- `before_render` / `after_render`：相机、灯光和渲染产物检查。
- `before_fix`：强制 checkpoint。
- `after_fix`：检查是否达到最小改善。
- `on_success`：保存运行记录并累计 Recipe 成功次数。
- `on_repeated_pattern`：建议提取 Recipe。
- `on_recipe_promoted`：可选生成节点组、Operator 或插件。

## Recipe 生命周期

```text
ad-hoc ActionPlan
  → draft Recipe
  → 参数化
  → 成功运行至少三次
  → verified Recipe
  → 可选导出为 Geometry Nodes / Operator / Add-on
```

晋升阈值应按任务风险配置，而不是完全依赖固定次数。

## 下一步

1. 实现当前 Blender MCP 的 `BlenderGateway` adapter。
2. 为十个高频 Blender 操作定义稳定工具 schema。
3. 接入一个代码模型和一个视觉模型。
4. 建立第一个端到端任务及其 EvalSpec。
5. 添加 SceneSnapshot 差异检查和 Recipe 插值解析。
