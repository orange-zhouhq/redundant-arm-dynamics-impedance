# Redundant 7-DOF Arm Dynamics Identification & Cartesian Impedance Control

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

面向**通用 7 轴冗余机械臂**的动力学辨识激励设计、物理一致性参数辨识（$M(q) \succ 0$）与动态一致零空间笛卡尔阻抗控制开源参考实现及技术文章。

> **开源脱敏声明**：本仓库仅包含通用机器人动力学与控制算法、合成模型验证及通用 7 轴示例激励轨迹，**不包含任何特定商业机器人本体的 URDF、CAD 网格、私有软限位、实机标定参数或专有中间件接口**。适配具体机型时，只需替换 `trajectories/config_generic_7dof.json` 中的关节软限位与自定义几何碰撞回调即可。

---

## 核心内容导览

| 模块 | 路径 | 说明 |
| :--- | :--- | :--- |
| **技术文章初稿** | [docs/redundant_arm_id_and_impedance.md](docs/redundant_arm_id_and_impedance.md) | 完整工程文章：从三段式辨识激励设计、JTS/电流观测解耦、物理正定惯量拟合，到动态一致零空间笛卡尔阻抗与双臂协同导纳 |
| **三段式激励轨迹** | [trajectories/generate_7dof_excitation.py](trajectories/generate_7dof_excitation.py)<br>[trajectories/generated_200Hz/](trajectories/generated_200Hz/) | 通用 7 轴 200 Hz 激励轨迹生成器及预生成示例：`static_grid_200Hz.csv`（32 点静态重力网格）、`stribeck_200Hz.csv`（逐轴三档速 Stribeck 扫速）、`fourier_ident_200Hz.csv`（5 谐波动态傅里叶，2.5–3.5 rad/s²） |
| **动力学辨识求解器** | [identification/dynamics_model.py](identification/dynamics_model.py)<br>[identification/identify_7dof.py](identification/identify_7dof.py)<br>[identification/demo_synthetic_identification.py](identification/demo_synthetic_identification.py) | 通用 7 轴 RNEA/CRBA 动力学引擎 + 三阶段联合辨识（静态重力 & JTS `(s, o)` 标定 → Stribeck 非线性摩擦 → 伪惯量 Cholesky 物理正定 $M(q) \succ 0$ 约束优化） |
| **笛卡尔阻抗 & 双臂协同导纳** | [cartesian_impedance/cpp/](cartesian_impedance/cpp/)<br>[cartesian_impedance/python/](cartesian_impedance/python/) | 零堆内存 1 kHz 级 **C++17 (Eigen3)** 核心实现 + 同步 **Python/NumPy** 参考实现：动态一致零空间投影、速度前馈阻尼、载荷重力与腕部力臂前馈、基于外力矩的碰撞软化 $\alpha_{\text{coll}}$、双臂共享虚拟负载 3D 协同导纳 |

---

## 整体分层架构

```mermaid
flowchart TD
    A["三段式激励轨迹 (200 Hz)<br/>① 静态重力网格  ② Stribeck 扫速  ③ 5谐波傅里叶"] --> B["物理一致性动力学辨识<br/>重力 g(q) + JTS (s,o) + Stribeck 摩擦 + 正定惯量 M(q)≻0"]
    B --> C["1 kHz 外力观测器<br/>τ_ext = (τ_JTS - o)/s - g(q)"]
    B --> D["动态一致零空间投影<br/>N_dyn^T = I - J^T (J M^-1 J^T)^-1 J M^-1"]
    C --> E["笛卡尔阻抗控制 (C++17 / Python)<br/>末端刚度阻尼 + 速度前馈 + 碰撞软化 α_coll + 载荷力臂前馈"]
    D --> E
    C --> F["双臂协同导纳外环<br/>共享虚拟负载 Δp_coop, Δv_coop + 6D 雅可比力解耦"]
    F --> E
    E --> G["关节力矩指令 τ_cmd (CST)"]
```

---

## 快速上手

### 1. 生成与审计 200 Hz 三段式激励轨迹

```bash
python3 trajectories/generate_7dof_excitation.py \
  --config trajectories/config_generic_7dof.json \
  --out-dir trajectories/generated_200Hz
```

### 2. 运行合成数据端到端动力学辨识验证

```bash
python3 identification/demo_synthetic_identification.py
```

脚本会在通用 7 轴模型上注入 JTS 增益/零偏、Stribeck 摩擦与测量噪声，依次完成三阶段辨识，并对比**无约束最小二乘**与**物理正定约束（$M(q) \succ 0$）**在独立验证集上的力矩 RMS 与 $M(q)$ 最小特征值。

### 3. 编译并运行 C++17 笛卡尔阻抗单元测试

```bash
cmake -S cartesian_impedance/cpp -B cartesian_impedance/cpp/build
cmake --build cartesian_impedance/cpp/build -j4
ctest --test-dir cartesian_impedance/cpp/build --output-on-failure
```

### 4. 运行全套 Python 自动化测试

```bash
python3 tests/test_all.py
```

---

## License

MIT License — see [LICENSE](LICENSE).
