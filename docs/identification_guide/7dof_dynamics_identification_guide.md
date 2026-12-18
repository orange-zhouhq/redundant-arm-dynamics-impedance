# 面向力矩控制 7 自由度冗余机械臂的双链物理一致动力学辨识：从激励轨迹设计、数据采集到物理正定求解与验证

**版本**：v2.0（开源脱敏参考版）  
**适用对象**：配备关节力矩传感器（JTS）与电机电流双通道的通用 7 自由度串联冗余机械臂（S-R-S 构型）  
**代码仓库**：`redundant-arm-dynamics-impedance`（纯 NumPy / C++17 开源参考实现）

---

## 摘要

高精度且满足物理一致性的动力学模型是 7 自由度（7-DOF）冗余机械臂实现无腕部六维力柔顺拖动、低阈值碰撞检测与动态一致零空间笛卡尔阻抗控制的基础。工程实践中，传统“单条傅里叶轨迹 + 无约束最小二乘”辨识方案常因参数共线、传感器刻度偏置膨胀、原点惯量先验锁定以及非物理负特征值等问题，导致重力补偿漂浮或复合刚体算法（CRBA）质量矩阵 $M(q)$ 丧失正定性。本文系统阐述了一套完整的**双链解耦（A 链输出侧 JTS / B 链传动电机侧）物理一致动力学辨识方法与工程实施流程**，完整覆盖：（1）三段式正交激励与基参数条件数优化傅里叶轨迹设计（含起止零速零加速度正交投影及跨速度缩放）；（2）高信噪比数据采集规范与相位一致信号预处理（零相位 Butterworth 滤波、四阶中心差分、多周期同步平均与静止窗 Tare 提取）；（3）Stage 3A 无偏传感器空间静态标定（CAD 质量锚定、有界质心、2-DOF 基座倾角与 JTS 刻度/零偏联合辨识）、平行轴定理先验平移修正、Stage 3B 质心 4×4 伪惯量 Loewner 盒约束半正定规划（SDP）及纯 NumPy Cholesky-SPD 求解器，以及 B 链非对称 Stribeck 摩擦与折算转子惯量解耦辨识。在通用 7-DOF 合成基准上的全流程验证表明：该方法将基座安装倾角估计误差控制在 $0.04^\circ$ 以内，独立傅里叶验证段电机侧平均 RMS 降至 $0.0752\;\text{N}\cdot\text{m}$、A 链刚体平均 RMS 降至 $0.1123\;\text{N}\cdot\text{m}$，并在全工作空间严格保证 $\lambda_{\min}(M(q)) > 0$。

**关键词**：7 自由度冗余机械臂；动力学辨识；双链解耦；激励轨迹优化；物理一致性；伪惯量半正定规划；非对称 Stribeck 摩擦

---

## 目录

1. 引言与工程问题定义
2. 7 自由度冗余臂双链动力学建模
3. 三段式正交激励轨迹设计与基参数条件数优化
4. 数据采集规范与相位一致信号预处理
5. 双链分阶段物理一致辨识算法与实施流程
6. 开源合成基准实验与结果分析
7. 真机部署、拖动调优与常见问题排查清单
8. 参考文献

---

## 1. 引言与工程问题定义

在 7 自由度冗余机械臂的周期同步力矩控制（CST）落地过程中，动力学模型承担着三项核心职责：

1. **重力补偿与外力观测**：在无腕部六维力传感器的构型下，1 kHz 外力观测器依赖标定后的关节力矩传感器（JTS）与静态重力模型计算净外力矩 $\tau_{\text{ext}} = (\tau_{\text{JTS}} - o)/s - \tau_g(q)$。若静态残差超过 $0.5\text{--}1.0\;\text{N}\cdot\text{m}$，柔顺拖动会出现明显下沉、上飘或碰撞误触发。
2. **动态一致零空间解耦**：Khatib 操作空间阻抗控制要求质量矩阵 $M(q) \succ 0$ 在全工作空间严格正定，从而保证惯性加权伪逆 $M(q)^{-1} J^T (J M(q)^{-1} J^T)^{-1}$ 数值良态。无约束最小二乘（OLS）辨识出的非物理惯量参数极易导致 $\lambda_{\min}(M(q)) \le 0$，使推肘部避障时末端发生严重耦合偏移。
3. **传动摩擦与惯性前馈补偿**：谐波减速器在低速起步段存在显著的非对称 Stribeck 负斜率摩擦特性，叠加电机折算转子惯量 $I_m N^2 \ddot{q}$，若直接混入刚体参数辨识，会严重污染连杆惯量估计并降低拖动顺滑度。

针对上述痛点，本文采用**双链解耦架构**：利用输出侧 JTS 天然隔离减速器内部摩擦与转子惯量的物理特性，将辨识拆分为 **A 链（JTS 输出侧刚体动力学）** 与 **B 链（电机侧传动摩擦与转子惯量）**，并在每一步引入严格的物理一致性约束与统计无偏准则。

---

## 2. 7 自由度冗余臂双链动力学建模

### 2.1 A 链输出侧刚体动力学与线性回归形式

考虑通用 7 自由度串联机械臂（球肩–铰肘–球腕，S-R-S 构型）。设关节角、角速度与角加速度分别为 $q, \dot{q}, \ddot{q} \in \mathbb{R}^7$。根据 Featherstone 空间矢量代数与递归牛顿-欧拉算法（RNEA）[1]，连杆输出侧（JTS 测量侧）刚体逆动力学方程为：

$$\tau_{\text{rb}} = M(q)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) = Y(q, \dot{q}, \ddot{q})\,\pi$$

其中 $\pi = [\pi_1^T, \dots, \pi_7^T]^T \in \mathbb{R}^{70}$ 为 7 个连杆的 10 维标准惯性参数堆叠向量，第 $i$ 个连杆在连杆原点坐标系下的惯性参数定义为：

$$\pi_i = \begin{bmatrix} m_i,\; h_{ix},\; h_{iy},\; h_{iz},\; I_{xx,i},\; I_{xy,i},\; I_{xz,i},\; I_{yy,i},\; I_{yz,i},\; I_{zz,i} \end{bmatrix}^T$$

式中 $m_i$ 为连杆质量，$h_i = m_i c_i \in \mathbb{R}^3$ 为一阶质量矩（$c_i$ 为质心位置），$I_{O,i}$ 为连杆原点惯量张量。

### 2.2 精确线性重力基分解与 2-DOF 基座倾角建模

实际安装中，机械臂基座常存在 $0.5^\circ\text{--}2.5^\circ$ 的微小水平倾角。若忽略基座倾角，J1 轴会出现不可解释的周期性静态残差，且该误差会被错误吸收到连杆质心 $c_i$ 中。令基座重力向量由 2-DOF 滚转/俯仰倾角 $(r_x, r_y)$ 参数化：

$$g(r_x, r_y) = R_y(r_y) R_x(r_x) \begin{bmatrix} 0 \\ 0 \\ -g_0 \end{bmatrix} = \begin{bmatrix} -g_0 \cos r_x \sin r_y \\ g_0 \sin r_x \\ -g_0 \cos r_x \cos r_y \end{bmatrix}$$

由于静态重力项对重力加速度向量 $g = [g_x, g_y, g_z]^T$ 严格线性，静态重力回归矩阵可精确分解为三组单位重力基矩阵的线性组合：

$$Y_g(q; g) = g_x Y_{g_x}(q) + g_y Y_{g_y}(q) + g_z Y_{g_z}(q)$$

在优化循环前仅需预计算一次 $(Y_{g_x}, Y_{g_y}, Y_{g_z})$，即可在迭代中以纯矩阵乘法实现毫秒级精确解析梯度求导（见 `identification/dynamics_model.py` 中 `gravity_basis_regressors`）。

### 2.3 4×4 伪惯量矩阵与物理一致性充分必要条件

根据 Traversaro 等 [5] 与 Wensing 等 [6] 的刚体物理一致性理论，连杆参数 $\pi_i$ 对应真实非负质量分布（满足 $m_i > 0$、惯量张量正定且满足三角不等式）的充分必要条件是其 4×4 伪惯量矩阵严格正定：

$$J_i(\pi_i) = \begin{bmatrix} \Sigma_{O,i} & h_i \\ h_i^T & m_i \end{bmatrix} \succ 0, \qquad \Sigma_{O,i} = \frac{1}{2}\operatorname{tr}(I_{O,i}) E_3 - I_{O,i}$$

由 Schur 补定理，$J_i \succ 0$ 等价于 $m_i > 0$ 且质心二阶矩矩阵 $\Sigma_{C,i} = \Sigma_{O,i} - m_i c_i c_i^T \succ 0$。当全部 7 个连杆满足 $J_i \succ 0$ 时，由复合刚体算法（CRBA）[1] 构造的全局质量矩阵 $M(q)$ 在任意构型 $q \in \mathbb{R}^7$ 下必然严格正定 $M(q) \succ 0$。

### 2.4 B 链传动侧非对称 Stribeck 摩擦与折算转子惯量

电机侧力矩 $\tau_{\text{motor}}$ 与标定后输出侧力矩 $\tau_{\text{JTS,cal}}$ 的差值直接分离出传动链（谐波减速器 + 电机转子）的动力学：

$$\tau_{\text{trans}} = \tau_{\text{motor}} - \tau_{\text{JTS,cal}} = I_{a}\,\ddot{q} + \tau_{\text{fric}}(\dot{q}) + b_{\text{mot}}$$

其中 $I_a = \operatorname{diag}(a_1, \dots, a_7) \succeq 0$ 为电机折算转子惯量（`armature`），$b_{\text{mot}}$ 为每趟电机零偏。考虑到谐波减速器与内部线束在正/反旋转方向上常存在 10%–30% 的摩擦不对称性，采用光滑混合的非对称 Stribeck + 库仑 + 粘性摩擦模型 [4]：

$$\tau_{\text{fric},j}(\dot{q}_j) = w_+(\dot{q}_j)\,\tau_{\text{str},j}^{+}(\dot{q}_j) + \big(1 - w_+(\dot{q}_j)\big)\,\tau_{\text{str},j}^{-}(\dot{q}_j), \qquad w_+(\dot{q}_j) = \frac{1 + \tanh(\dot{q}_j / v_\varepsilon)}{2}$$

$$\tau_{\text{str},j}^{\pm}(\dot{q}_j) = \tanh\!\left(\frac{\dot{q}_j}{v_\varepsilon}\right)\left[ f_{c,j}^{\pm} + (f_{s,j}^{\pm} - f_{c,j}^{\pm})\exp\!\left(-\left|\frac{\dot{q}_j}{v_{s,j}^{\pm}}\right|^{\delta}\right)\right] + f_{v,j}^{\pm}\dot{q}_j$$

---

## 3. 三段式正交激励轨迹设计与基参数条件数优化

将全部重力、摩擦与惯量参数塞入单条傅里叶轨迹会导致严重的参数共线与低速 Stribeck 区间欠激励。本文采用**职责正交的三段式 200 Hz 连续激励轨迹**，并引入**基参数条件数优化与跨速度缩放**（实现见 `trajectories/generate_7dof_excitation.py`）。

### 3.1 三段式激励架构总览

| 阶段 | 轨迹形式 | 运动学特征 | 核心辨识目标 | 关键设计准则 |
| :--- | :--- | :--- | :--- | :--- |
| **阶段① 静态重力网格** | 32 个覆盖工作区的锚点与均匀位姿，五次多项式平滑过渡 + 每点静置 1.5 s | 过渡峰值速度 $\le 0.50\;\text{rad/s}$，稳态 $\dot{q}=\ddot{q}=0$ | 重力项 $\tau_g(q)$、JTS `(s, o)`、2-DOF 基座倾角、CoM 修正 | 7 轴重力基参数约 18–21 个，32 点×7 轴 = 224 方程 >10 倍超定 |
| **阶段② 逐轴多速 Stribeck 扫速** | 固定宽敞外展基姿，J1→J7 逐轴正/反向匀速梯形扫速（`0.04 / 0.14 / 0.42 rad/s`） | 恒速段 $\ddot{q}=0$，余弦平滑加减速 | B 链正/反向非对称 Stribeck 摩擦 `(fc±, fs±, vs±, fv±)` | 恒速段惯性项严格为零，清晰刻画极低速 Stribeck 下凹区与中高速粘性斜率 |
| **阶段③ 基参数优化傅里叶激励** | 5 谐波周期傅里叶（主拟合 + 独立验证段 + 50% 跨速度段） | 峰值速度 `1.0–1.6 rad/s`，峰值加速度 `2.5–3.5 rad/s²` | A 链 4×4 伪惯量 `M(q)` 与 B 链折算转子惯量 `armature` | 最小化基参数条件数 $\kappa(X_{\text{base}})$，起止零速零加速度无冲击 |

### 3.2 基参数提取与起止零速零加速度正交投影

对于 $K=5$ 谐波有限项傅里叶轨迹 [3]：

$$q_j(t) = q_{0,j} + \sum_{k=1}^{K}\Big[A_{j,k}\sin(k\omega_f t) + B_{j,k}\cos(k\omega_f t)\Big]$$

其解析速度与加速度满足 $\dot{q}_j(0)=\dot{q}_j(T)=0$ 且 $\ddot{q}_j(0)=\ddot{q}_j(T)=0$ 的充要条件为线性约束 $\sum_{k=1}^K k A_{j,k} = 0$ 与 $\sum_{k=1}^K k^2 B_{j,k} = 0$。优化过程中，对任意候选系数矩阵 $(A, B)$ 执行一次闭式正交投影：

$$A \leftarrow A - \frac{(A c_A^T)}{c_A c_A^T} c_A, \qquad B \leftarrow B - \frac{(B c_B^T)}{c_B c_B^T} c_B$$

其中 $c_A = [1, 2, \dots, K]$，$c_B = [1^2, 2^2, \dots, K^2]$。随后按各轴独立的位置、速度与加速度安全预算进行比例缩放（`fit_fourier_limits`），确保轨迹严格落在软限位安全裕度（$\ge 0.16\;\text{rad}$）内。

针对 A 链自由惯量列（7 连杆 × 6 惯量分量 = 42 列）与 7 轴力矩偏置列构成的增广回归矩阵 $X \in \mathbb{R}^{7N \times 49}$，采用列主元 QR 分解提取秩为 $r$（通用 7 轴模型中 $r = 38$）的线性独立基参数子集 $X_{\text{base}}$ [2]，以奇异值条件数 $\kappa(X_{\text{base}}) = \sigma_{\max}/\sigma_{\min}$ 最小化为目标执行随机探索 + 逐轴坐标精化。同时，保持 $(q_0, A, B)$ 不变而将基频缩放为 $0.5\,\omega_f$，即可得到空间路径完全相同、速度减半、加速度减为 $1/4$ 的**跨速度解耦验证轨迹**，用于直观检验惯性项与速度摩擦项是否彻底解耦。

![图 1：基参数条件数优化的 5 谐波傅里叶激励轨迹、起止零速零加速度边界与 100%/50% 跨速度缩放对比](figures/fig1_excitation_trajectories.png)

*图 1：在通用 7-DOF 模型上运行 `optimize_base_parameter_fourier` 的实测结果：（a）基参数秩 $r=38$，条件数由基线 $23.67$ 降至 $18.90$；（b）起止点满足精确零速零加速度（$<10^{-10}$），无接缝冲击；（c）50% 跨速度缩放保持路径不变，峰值速度减半、峰值加速度减为 1/4。*

---

## 4. 数据采集规范与相位一致信号预处理

高质量辨识的另一半取决于数据采集与信号预处理（实现见 `identification/signal_preprocessing.py`）。工程上需严格遵循以下五项规范：

1. **高频率同步采样与指令跟踪**：以 200 Hz–1 kHz 周期同步位置模式（CSP，建议经在线 Ruckig 梯形/S 曲线限幅）执行三段轨迹，同步记录时间戳 $t$、关节编码器位置 $q$、输出侧 JTS 力矩 $\tau_{\text{JTS}}$ 与电机相电流估算力矩 $\tau_{\text{motor}}$。
2. **静止窗 `per-run tare` 提取**：每趟采集起止保留至少 1.5–2.0 s 静止段（满足 $\max_j |\dot{q}_j| < 0.015\;\text{rad/s}$），取静止窗口内测量与先验模型残差的中位数作为本趟零偏（`extract_stationary_tare`），剥离传感器开机漂移与温漂。
3. **等间距重采样与同参数零相位低通滤波**：先线性重采样至严格均匀步长 $\Delta t$，再对**位置 $q(t)$、JTS 力矩 $\tau_{\text{JTS}}(t)$ 与电机力矩 $\tau_{\text{motor}}(t)$ 施加完全相同的 4 阶零相位双向 Butterworth 低通滤波**（截止频率建议为傅里叶最高谐波频率的 3–5 倍，通常 $5\text{--}8\;\text{Hz}$）。两端施加同参数零相位滤波可保证逆动力学方程 $Y(q, \dot{q}, \ddot{q})\pi = \tau$ 在全频段严格相位对齐，避免因果滤波引入相移导致的虚假粘性阻尼。
4. **滤波位置直接四阶中心差分**：不对原始含噪速度再次微分，而是直接对零相位滤波后的位置 $q(t)$ 用 $O(\Delta t^4)$ 精度中心差分计算速度与加速度：

$$\dot{q}_k = \frac{-q_{k+2} + 8q_{k+1} - 8q_{k-1} + q_{k-2}}{12\Delta t}, \qquad \ddot{q}_k = \frac{-q_{k+2} + 16q_{k+1} - 30q_k + 16q_{k-1} - q_{k-2}}{12\Delta t^2}$$

5. **多周期同步平均（Synchronous Averaging）**：对于连续运行 $M$ 个整周期的动态傅里叶轨迹，剔除首周期过渡态后，将剩余 $N = M - 1$ 个完整周期逐采样点折叠求平均（`synchronous_period_average`）。该操作在**完全不畸变任何激励谐波**的前提下，将非相关随机白噪声方差压缩至 $1/N$（信噪比提升 $\sqrt{N}$ 倍）。

---

## 5. 双链分阶段物理一致辨识算法与实施流程

完整的双链辨识流程由三个前后衔接、误差不串扰的核心阶段组成（实现见 `identification/identify_7dof.py`）。

### 5.1 Stage 3A：无偏传感器空间静态标定（A 链静态）

在静态工作区网格上，联合优化连杆质量 $m_i$、质心 $c_i$、JTS 刻度/零偏 $(s_j, o_j)$、2-DOF 基座倾角 $(r_x, r_y)$ 及可选双向逼近静摩擦滞回 $h_{\text{hyst},j}$。工程上有两项关键机制：

- **规避 `1/s` 刻度膨胀陷阱**：若在物理空间最小化 $\|( \tau_{\text{raw}} - o ) / s - \tau_g\|^2$，优化器可通过人为放大 $|s|$ 来缩小残差，造成系统性尺度偏差。改为**无偏传感器空间残差**：

$$r_{n,j} = \frac{s_j\,\tau_{g,j}(q_n;\, m, c, r_x, r_y) + o_j + h_{\text{hyst},j}\,\sigma_{n,j} - \tau_{\text{raw},n,j}}{|s_{\text{ref},j}|}$$

- **有界质量锚定与未激励轴刻度锁定**：通过 $\tanh$ 映射将质量严格锚定在 CAD 先验 $\pm 4\%$ 内、质心偏移限制在 $\pm 60\;\text{mm}$ 内，防止质量与 JTS 刻度发生全局共线漂移；对标称重力激励极弱的垂直基轴（如 J1），自动将其刻度锚定于 $s_{\text{ref}}$，彻底消除基座倾角与 J1 刻度的耦合。

### 5.2 平行轴定理先验平移修正（破除 CoM 锁定陷阱）

Stage 3A 将连杆质心由 CAD 先验 $c_{\text{cad},i}$ 修正至 $c_{\text{new},i}$ 后，若 Stage 3B 仍直接使用旧的 CAD 原点惯量 $I_{O,\text{cad},i}$ 作为正则先验，由于 $I_O = I_C + m(\|c\|^2 E_3 - c c^T)$，旧先验会反向将质心死锁回 $c_{\text{cad},i}$ 附近。正确做法是先提取 CAD 质心惯量 $I_{C,\text{cad},i}$，按质量比缩放后经**平行轴定理**重新平移至新质心（`parallel_axis_shift_origin_prior`）：

$$I_{O,\text{prior},i} = \frac{m_{\text{new},i}}{m_{\text{cad},i}}\,I_{C,\text{cad},i} + m_{\text{new},i}\Big(\|c_{\text{new},i}\|^2 E_3 - c_{\text{new},i} c_{\text{new},i}^T\Big)$$

### 5.3 Stage 3B：质心伪惯量 Loewner 盒约束 SDP（含纯 NumPy Cholesky-SPD 回退）

在 A 链标定后的动态傅里叶数据 $\tau_{\text{JTS,cal}}$ 上，锁定 Stage 3A 已高置信度辨识出的 $(m_i, h_i = m_i c_i)$，仅优化各连杆的 3×3 质心二阶矩矩阵 $\Sigma_{C,i}$，并施加 **Loewner 盒半正定约束**：

$$\min_{\{\Sigma_{C,i}\}} \frac{1}{N_{\text{dyn}}}\big\|Y_{\text{dyn}}\,\pi(\Sigma_C) - \tau_{\text{JTS,cal}}\big\|_2^2 + w_{\text{prior}} \sum_{i=1}^{7} \frac{\|\Sigma_{C,i} - \Sigma_{C,\text{prior},i}\|_F^2}{\operatorname{tr}(\Sigma_{C,\text{prior},i})^2}$$

$$\text{s.t.} \qquad 0.45\,\Sigma_{C,\text{prior},i} \preceq \Sigma_{C,i} \preceq 2.20\,\Sigma_{C,\text{prior},i}, \qquad i = 1,\dots,7$$

该凸半正定规划（当环境安装 `cvxpy` 时由 CLARABEL 求解）同时实现三重保证：（1）全局严格正定 $M(q) \succ 0$；（2）完整保留 Stage 3A 的静态重力精度，不发生动静打架；（3）彻底消除无界 SPD 求解中部分不可观惯量分量贴边塌缩至 $10^{-5}$ 的数值病态。当运行环境无 `cvxpy` 时，求解器自动无缝回退至纯 NumPy 解析梯度 L-BFGS 4×4 伪惯量 Cholesky 参数化（$J_i = L_i L_i^T \succ 0$）。

### 5.4 B 链传动解耦：非对称 Stribeck 与折算转子惯量辨识

构造传动侧力矩 $\tau_{\text{trans}} = \tau_{\text{motor}} - \tau_{\text{JTS,cal}}$，分两步解耦求解（`fit_bchain_asymmetric_stribeck_and_armature`）：

1. **恒速扫速段拟合非对称 Stribeck**：按 $\dot{q}_j > v_{\min}$ 与 $\dot{q}_j < -v_{\min}$ 将数据拆分为正/反两个子集；对每个候选 Stribeck 特征速度 $v_s$（对数网格 25 点），$[f_c,\, f_s - f_c,\, f_v]^T \ge 0$ 呈严格线性关系，经 3 变量精确非负最小二乘（NNLS）求得全局最优解。
2. **动态傅里叶段拟合折算转子惯量**：将已锁定的非对称摩擦从动态传动残差中扣除，逐轴求解非负约束线性最小二乘 $\tau_{\text{trans},j} - \tau_{\text{fric},j}(\dot{q}_j) \approx a_j \ddot{q}_j + b_{\text{mot},j}$（$a_j \ge 0$），无共线地分离出电机折算转子惯量与每趟电机零偏。

---

## 6. 开源合成基准实验与结果分析

为保证 100% 可复现性与开源脱敏合规，所有验证均基于本仓库通用 7-DOF S-R-S 模型执行（可通过 `python3 identification/demo_synthetic_identification.py` 与 `python3 tests/test_all.py` 一键复现）。合成基准在 CAD 先验基础上注入了质量/质心偏差、$\sim 1^\circ$ 的 2-DOF 基座安装倾角（$r_x = 1.03^\circ, r_y = -0.80^\circ$）、JTS 刻度/零偏失准（$\pm 5\%$ 增益、最大 $1.40\;\text{N}\cdot\text{m}$ 零偏）、18% 正反向非对称 Stribeck 摩擦、折算转子惯量及传感器高斯白噪声。

### 6.1 静态重力与基座倾角标定结果（Stage 3A）

![图 2：Stage 3A 无偏传感器空间静态重力标定各轴残差及基座倾角/JTS 标定恢复精度](figures/fig2_stage3a_static_and_tilt.png)

*图 2：Stage 3A 在 32 点静态工作区网格上的表现：（a）引入 2-DOF 基座倾角后，未校准 CAD 先验的高额静态误差及无倾角模型的残留误差均被压低至传感器噪声本底（平均 $0.0572\;\text{N}\cdot\text{m}$）；（b）滚转/俯仰基座倾角估计误差均小于 $0.04^\circ$（实测 $[0.0104^\circ,\, 0.0372^\circ]$）。*

### 6.2 物理一致性与独立傅里叶验证对比（Stage 3B）

| 辨识方法 | 独立傅里叶验证段平均 RMS ($\text{N}\cdot\text{m}$) | 100 组随机位形 $\lambda_{\min}(M(q))$ ($\text{kg}\cdot\text{m}^2$) | 全局严格正定 $M(q) \succ 0$ | 关键工程特性 |
| :--- | :---: | :---: | :---: | :--- |
| 仅 CAD 先验（未辨识） | `1.4036` | `+0.002803` | 是 | 力矩误差极大，无法用于高精度重力补偿 |
| 传统无约束最小二乘（OLS） | `0.0542` | **`-0.010544`** | **否（CRBA 失效）** | 出现负特征值，零空间控制发散 |
| 三段式 + Cholesky-SPD（纯 NumPy） | `0.0512` | `+0.001570` | 是 | 零外部求解器依赖，100% 物理正定 |
| **双链 B1（Stage 3A 倾角/CoM + Stage 3B Loewner SDP + B 链非对称 Stribeck/转子惯量）** | **`0.0752`（电机）/ `0.1123`（A 链）** | **`+0.001606`** | **是（倾角误差 $<0.04^\circ$）** | A/B 链彻底解耦，无 CoM 锁定与贴边退化 |

![图 3：无约束 OLS 与 Stage 3B 物理正定辨识在 200 组随机构型下的 M(q) 最小特征值分布及独立验证 RMS 对比](figures/fig3_stage3b_eigenvalues_and_sdp.png)

*图 3：（a）200 组随机构型下质量矩阵最小特征值分布，无约束 OLS 明显向左偏移甚至跌破零点，而 Stage 3B 严格位于正定安全区；（b）全 7 轴独立傅里叶验证段各轴 RMS 对比，Stage 3B 在保证物理一致性的同时保持与最优拟合相当的预测精度。*

### 6.3 B 链非对称 Stribeck 与电机侧全动力学验证

![图 4：B 链解耦非对称 Stribeck 摩擦拟合曲线与独立傅里叶验证段电机力矩跟踪残差](figures/fig4_bchain_stribeck_and_validation.png)

*图 4：（a）J2 轴传动残差 $\tau_{\text{motor}} - \tau_{\text{JTS,cal}}$ 随角速度分布，B 链求解器精准捕获了正反方向 18% 的摩擦不对称性与极低速 Stribeck 下凹特性；（b）独立验证段 J2 轴预测电机力矩与真值高度重合，残差接近白噪声水平，全 7 轴平均验证 RMS 为 $0.0752\;\text{N}\cdot\text{m}$，折算转子惯量平均绝对误差 $<0.02\;\text{kg}\cdot\text{m}^2$。*

---

## 7. 真机部署、拖动调优与常见问题排查清单

完成离线辨识与交叉验证后，将模型接入 1 kHz 实时力矩控制器（重力补偿拖动 / 笛卡尔阻抗）时，建议按以下工程清单逐项验收：

| 现象 / 异常 | 根因定位 | 排查与修正措施 |
| :--- | :--- | :--- |
| **静态重力补偿时末端缓慢下沉或上飘** | JTS 零偏温漂、基座安装倾角未标定，或工具/夹爪质心偏移 | 启动前在安全位姿执行静止窗 `tare` 校零；重新核对 Stage 3A 基座倾角 $(r_x, r_y)$ 与末端载荷参数 |
| **大臂拖动偏沉、小臂（J4–J7）轻飘** | 关节粘性阻尼 `kd` 过大，或各轴摩擦补偿比例 `friction_scale` 未按大/小臂差异化标定 | 保持重力模型不变，适当上调大臂静/库仑摩擦前馈比例、降低大臂 `kd`；小臂过飘时微降小臂摩擦补偿比例并保留少量阻尼防自激 |
| **纯重力补偿良好，开启笛卡尔阻抗推肘部时末端跟着晃** | 辨识质量矩阵 $M(q)$ 条件数恶化或出现非正定特征值，触发零空间退化 | 用 200+ 随机工作区位姿检查 $\lambda_{\min}(M(q))$，切换至 Stage 3B Loewner-SDP 或 Cholesky-SPD 模型 |
| **动态验证段高速误差大、低速误差小** | 位置与力矩滤波相位不一致，或 `armature` 与连杆惯量耦合 | 确认两端使用完全相同的零相位 Butterworth 滤波；使用 100% / 50% 跨速度傅里叶验证分离速度项与加速度项 |
| **辨识后连杆质心几乎未动（变化 < 2 mm）** | Stage 3B 仍使用旧 CAD 原点惯量先验，反向锁死了质心 | 在 Stage 3A 与 Stage 3B 之间启用 `parallel_axis_shift_origin_prior` 平移原点惯量先验 |

---

## 8. 参考文献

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
