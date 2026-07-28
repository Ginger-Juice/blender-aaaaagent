---
name: geometry nodes instance on points
keywords: 几何节点, 实例, instance, points, scatter, 顶点, 点云
---

# 几何节点：在点上实例化

当需要在网格顶点/点上散布实例时：

1. `create_primitive` 创建点源网格。
2. `create_primitive` 创建实例原型，设好尺寸。
3. `setup_instance_on_points`：
   - `target`: 点源物体 id
   - `instance`: 原型物体 id
   - `scale` / `align_to_normal` 按需
4. 不要只用空的 `add_modifier(kind=NODES)`——必须走 `setup_instance_on_points`。
5. 若场景已有相机/灯光，保持即可；否则再补相机与三点光。
