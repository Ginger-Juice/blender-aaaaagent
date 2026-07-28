---
name: hard surface modeling basics
keywords: 建筑, 硬表面, 机械, building, hard surface, mech, architecture
---

# 硬表面/建筑建模注意事项

- 所有尺寸使用米为单位，地面物体的底面应位于 Z=0（location.z = height/2）。
- 建筑类物体优先使用 block（带 width/depth/height 的立方体缩放），不要用默认 2m 立方体直接充当建筑。
- 多个物体之间避免完全共面（Z-fighting）：接触面错开至少 0.001m。
- 相机取景：建筑主体应占画面高度 60%–80%，镜头高度约为建筑高度的 1/3，略微仰视。
- 布光至少三点光；夜景需 set_world_background 低亮度冷色 + 高对比 key light。
