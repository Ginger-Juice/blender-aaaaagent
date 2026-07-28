---
name: thin surface modifier stack
keywords: 薄, 曲面, 薄片, shell, solidify, subdiv, 细分, 加厚, thin surface, 花瓣, 叶子, 叶片, 叶, petal, leaf, blade
---

# 薄曲面 + 修改器通用流程

适用于薄板、薄壳、叶片类、花瓣类等「先薄面再加厚」的建模：

1. 用薄面网格起步（`plane` / `create_blade_surface` 等），不要用厚 block 硬凑。
2. `add_modifier` `kind=SUBSURF`（常用 levels=2）。
3. `add_modifier` `kind=SOLIDIFY`（小 thickness，如 0.002–0.01）。
4. `assign_material` 指定材质；参数名用 `target=`。
5. 保留场景已有内容与相机/灯光，除非用户要求改动。
