# 冗余 7 轴机械臂动力学辨识与笛卡尔阻抗控制

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) | **简体中文**

面向**通用 7 轴冗余机械臂**的开源算法仓库与工程技术文章，系统涵盖：**三段式 200 Hz 激励轨迹设计**、**物理正定约束（$M(q) \succ 0$）动力学联合辨识**、**动态一致零空间笛卡尔阻抗控制**以及**双臂协同导纳**（提供零堆内存 C++17 与纯 NumPy 参考实现）。

> **开源脱敏声明**：本仓库仅包含通用机器人动力学与控制算法、合成模型验证及通用 7 轴示例激励轨迹，**不包含任何特定商业机器人本体的 URDF、CAD 网格、私有软限位、实机标定参数或专有中间件接口**。适配具体机型时，只需替换 `trajectories/config_generic_7dof.json` 中的关节软限位并注入自定义碰撞校验回调即可。

---

## 仓库目录导览

| 模块 | 路径 | 说明 |
| :--- | :--- | :--- |
| **技术文章初稿** | [docs/redundant_arm_id_and_impedance.md](docs/redundant_arm_id_and_impedance.md) | 完整工程文章：从三段式辨识激励设计、JTS/电流静态标定取舍、伪惯量 Cholesky 正定约束辨识，到动态一致零空间笛卡尔阻抗与双臂协同导纳（含完整学术文献索引 `[1]–[12]`） |
| **三段式激励轨迹** | [trajectories/generate_7dof_excitation.py](trajectories/generate_7dof_excitation.py)<br>[trajectories/generated_200Hz/](trajectories/generated_200Hz/) | 通用 7 轴 200 Hz 激励轨迹生成器及预生成文件：`static_grid_200Hz.csv`（32 点五次静态重力网格）、`stribeck_200Hz.csv`（逐轴三档速 Stribeck 扫速）、`fourier_ident_200Hz.csv`（5 谐波动态傅里叶，`2.5–3.5 rad/s²`） |
| **动力学辨识求解器** | [identification/dynamics_model.py](identification/dynamics_model.py)<br>[identification/identify_7dof.py](identification/identify_7dof.py)<br>[identification/demo_synthetic_identification.py](identification/demo_synthetic_identification.py) | 纯 NumPy Featherstone RNEA/CRBA 动力学引擎 + 精确 $7 \times 70$ 惯性回归矩阵 + 三阶段求解器：JTS `(s, o)` 与静态重力标定 → 1D 网格精确 NNLS Stribeck 摩擦拟合 → 解析梯度 L-BFGS $4 \times 4$ 伪惯量 Cholesky 正定优化（$J_i = L_i L_i^T \succ 0$） |
| **笛卡尔阻抗与双臂协同导纳** | [cartesian_impedance/cpp/](cartesian_impedance/cpp/)<br>[cartesian_impedance/python/](cartesian_impedance/python/) | 零堆内存 1 kHz 级 **C++17 (Eigen3)** 核心实现 + 同步 **Python/NumPy** 参考实现：Khatib 动态一致零空间投影、速度前馈阻尼、载荷重力与 3D 腕部力臂前馈、基于外力矩的碰撞软化 $\alpha_{\text{coll}}$、共享虚拟负载 3D 双臂协同导纳 |

---

## 整体控制与辨识架构

```mermaid
flowchart TD
    A["三段式激励轨迹 (200 Hz)<br/>① 静态重力网格  ② Stribeck 扫速  ③ 5谐波傅里叶"] --> B["物理一致性动力学辨识<br/>重力 g(q) + JTS (s,o) + Stribeck 摩擦 + 正定惯量 M(q)≻0"]
    B --> C["1 kHz 外力观测器<br/>τ_ext = (τ_JTS - o)/s - g(q)"]
    B --> D["动态一致零空间投影<br/>N_dyn^T = I - J^T (J M^-1 J^T)^-1 J M^-1"]
    C --> E["笛卡尔阻抗控制 (C++17 / Python)<br/>6D 刚度阻尼 + 速度前馈 + 碰撞软化 α_coll + 载荷力臂前馈"]
    D --> E
    C --> F["双臂协同导纳外环<br/>共享虚拟负载 Δp_coop, Δv_coop + 6D 雅可比力解耦"]
    F --> E
    E --> G["关节力矩指令 τ_cmd (CST)"]
```

---

## 合成基准验证结果

在通用 7 轴模型上注入约 15% 惯性偏差、JTS 增益/零偏、Stribeck 非线性摩擦与 `0.18 N·m` 测量噪声，运行 `identification/demo_synthetic_identification.py` 的实测对比：

| 方法 | 独立傅里叶验证段平均 RMS (N·m) | 100 组随机位形 $\lambda_{\min}(M(q))$ | 全局 $M(q) \succ 0$ |
| :--- | :---: | :---: | :---: |
| 仅 CAD 先验（未辨识） | `1.4036` | `+0.002803` | 是（力矩误差大） |
| 传统无约束最小二乘（OLS） | `0.0542` | **`-0.010544`** | **否（CRBA 失效）** |
| **三段式 + 伪惯量 Cholesky 正定约束** | **`0.0512`** | **`+0.001570`** | **是（100% 物理正定）** |

---

## 快速上手

### 1. 生成与审计 200 Hz 三段式激励轨迹

```bash
python3 trajectories/generate_7dof_excitation.py \
  --config trajectories/config_generic_7dof.json \
  --out-dir trajectories/generated_200Hz
```

### 2. 运行端到端合成动力学辨识对比

```bash
python3 identification/demo_synthetic_identification.py
```

### 3. 编译并运行 C++17 笛卡尔阻抗单元测试

依赖 `CMake >= 3.16`、C++17 编译器与 `Eigen3 >= 3.3`：

```bash
cmake -S cartesian_impedance/cpp -B cartesian_impedance/cpp/build
cmake --build cartesian_impedance/cpp/build
ctest --test-dir cartesian_impedance/cpp/build --output-on-failure
```

### 4. 运行全套 Python 自动化验证

```bash
python3 tests/test_all.py
```

---

## 参考文献

1. R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer US, 2008.
2. M. Gautier and W. Khalil, "Direct calculation of minimum set of inertial parameters of serial robots," *IEEE Transactions on Robotics and Automation*, vol. 6, no. 3, pp. 368–373, 1990.
3. J. Swevers, C. Ganseman, D. B. Tükel, J. De Schutter, and H. Van Brussel, "Optimal robot excitation and identification," *IEEE Transactions on Robotics and Automation*, vol. 13, no. 5, pp. 730–740, 1997.
4. B. Armstrong-Hélouvry, P. Dupont, and C. Canudas de Wit, "A survey of models, analysis tools and compensation methods for the control of machines with friction," *Automatica*, vol. 30, no. 7, pp. 1083–1138, 1994.
5. S. Traversaro, S. Brossette, A. Escande, and F. Nori, "Identification of fully physical consistent inertial parameters using optimization on manifolds," in *Proc. IEEE/RSJ Int. Conf. on Intelligent Robots and Systems (IROS)*, 2016, pp. 5446–5453.
6. P. M. Wensing, S. Kim, and J.-J. E. Slotine, "Linear matrix inequalities for physically consistent inertial parameter identification: A statistical perspective on the mass distribution," *IEEE Robotics and Automation Letters (RA-L)*, vol. 3, no. 1, pp. 60–67, 2018.
7. N. Hogan, "Impedance control: An approach to manipulation: Part I–III," *ASME Journal of Dynamic Systems, Measurement, and Control*, vol. 107, no. 1, pp. 1–24, 1985.
8. O. Khatib, "A unified approach for motion and force control of robot manipulators: The operational space formulation," *IEEE Journal on Robotics and Automation*, vol. 3, no. 1, pp. 43–53, 1987.
9. A. De Luca, A. Albu-Schäffer, S. Haddadin, and G. Hirzinger, "Collision detection and safe reaction with the DLR-III lightweight manipulator arm," in *Proc. IEEE/RSJ Int. Conf. on Intelligent Robots and Systems (IROS)*, 2006, pp. 1623–1630.
10. A. Albu-Schäffer, C. Ott, and G. Hirzinger, "A unified passivity-based control framework for position, torque and impedance control of flexible joint robots," *The International Journal of Robotics Research (IJRR)*, vol. 26, no. 1, pp. 23–39, 2007.
11. F. Caccavale, P. Chiacchio, A. Marino, and L. Villani, "Six-DOF impedance control of dual-arm cooperative manipulators," *IEEE/ASME Transactions on Mechatronics*, vol. 13, no. 5, pp. 576–586, 2008.
12. C. Ott, R. Mukherjee, and Y. Nakamura, "A hybrid system framework for unified impedance and admittance control," *Journal of Intelligent & Robotic Systems*, vol. 78, no. 3–4, pp. 359–375, 2015.

---

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
