# 冗余 7 轴机械臂的动力学辨识与笛卡尔阻抗控制：从三段式激励设计到无腕部六维力的全身柔顺

> **摘要**：在 7 轴冗余机械臂的力矩控制（CST）落地过程中，**动力学辨识**与**笛卡尔阻抗控制**从来不是两件孤立的事。重力残差过大，会导致无腕部六维力（仅靠关节力矩传感器 JTS）的柔顺控制频繁误触发或漂移；惯量矩阵失去物理正定性（`M(q)` 出现负特征值），则会让动态一致零空间投影退化，推肘部时末端跟着晃。本文系统梳理了一套经过工程验证的**三段式激励轨迹设计**、**物理正定约束（`M(q) > 0`）联合辨识方法**，以及**面向单臂全身柔顺与双臂协同搬运的笛卡尔阻抗架构**，并附完整可复现的 Python 与 C++17 开源参考代码。

---

## 一、为什么把“动力学辨识”和“笛卡尔阻抗”放在一起讲？

很多团队在做 7 轴冗余臂笛卡尔阻抗控制时，容易把精力全花在调刚度矩阵 `K_x`、阻尼比 `ζ` 上，结果一上真机就遇到三个典型现象：

1. **刚度一调软，末端就开始缓慢下沉或漂移** —— 本质是静态重力模型 `τ_g(q)` 或关节力矩传感器（JTS）零偏/刻度不准；
2. **轻轻碰一下桌面或人手，要么像铁块一样硬顶，要么还没碰到就自己“发软”** —— 本质是 1 kHz 外力观测器里的模型残差达到了 3–6 N·m，直接淹没了真实接触外力：

$$
\tau_{\text{ext}} = \frac{\tau_{\text{JTS}} - o}{s} - \tau_g(q)
$$

3. **推肘部做零空间避碰时，末端跟着明显偏移** —— 本质是辨识出的惯量参数出现**非物理负质量/负对角惯量**，导致复合刚体算法（CRBA）[1] 算出的质量矩阵 `M(q)` 丧失正定性，控制器不得不退化回纯运动学伪逆投影，丢失了操作空间惯性解耦能力 [8]。

换句话说：**高精度、物理自洽的动力学模型，是冗余臂高质量笛卡尔阻抗的地基。**

---

## 二、三段式激励轨迹设计：为什么一条傅里叶轨迹不够？

传统动力学辨识常把所有参数塞进一条有限项傅里叶激励轨迹 [3] 里一把最小二乘拟合，工程上很容易踩三个坑：
- **参数共线串扰**：动态段里低速摩擦、重力与惯量耦合在一起，经常拟合出极大的虚假粘性摩擦或负质量；
- **低速 Stribeck 区间欠激励**：谐波减速器在极低速（`0.01–0.15 rad/s`）起步段有明显的 Stribeck 负斜率摩擦特性 [4]，高速正弦过零一闪而过根本抓不住；
- **安全与激励矛盾**：盲目追求大条件数容易撞软限位、撞立柱或超关节加减速上限。

更稳妥且高信噪比的工程做法，是把激励拆成**职责正交的三段连续 200 Hz 轨迹**（均可直接喂给 1 kHz 在线 Ruckig / CSP 位置环采集）：

| 阶段 | 轨迹形式 | 速度 / 加速度特征 | 核心辨识目标 | 工程要点 |
| :--- | :--- | :--- | :--- | :--- |
| **① 静态工作区重力网格** | 32 个工作区锚点 + 空间均匀位姿，五次多项式平滑过渡，每点稳态静置 1.5 s | 过渡峰值速度 ≤ 0.50 rad/s（真机采点建议 `0.25 rad/s`），稳态速度与加速度均为 0 | 重力项 `τ_g(q)` 与 JTS 刻度/零偏 `(s, o)` | 7 轴线性独立重力基参数仅 ~18–21 个，32 点 × 7 轴 = 224 个方程已 >10 倍超定 |
| **② 逐轴多速 Stribeck 扫速** | 固定在宽敞外展基姿，J1→J7 逐轴往返匀速梯形扫速（`0.04 / 0.14 / 0.42 rad/s` 三档各正反一趟） | 恒定低中速段加速度为 0，加减速段余弦平滑、零跳变 | 输出侧轴承/线束滞回（JTS）+ 电机侧谐波 Stribeck 摩擦（电机电流） | 恒速段惯性项严格为零，正反速度相减 `(τ(+v) - τ(-v)) / 2` 直接剥离重力，干净提取摩擦曲线 |
| **③ 5 谐波动态傅里叶激励** | 主拟合段 5 整周期（36 s，0.14–0.69 Hz）+ 停顿 + 独立验证段 3 整周期（18 s，0.17–0.83 Hz），起止 2 s 余弦窗 | 峰值速度约 `0.9–1.1 rad/s`，**峰值加速度 `2.5–3.5 rad/s²`** | 惯量矩阵 `M(q)` 与科氏/离心力 `C(q, q̇)q̇` | 必须独立留出不同基频的验证段防止过拟合；全轴幅值逐轴精确标定，保证既充分激发惯量又不越界 |

### 工程细节：有输出侧 JTS vs 纯电机电流，静态网格要不要做“双向逼近”？

这是一个很实际的区别：
- **若机械臂配备输出侧关节力矩传感器（JTS）**：JTS 位于谐波减速器连杆输出侧，静止时天然隔离了减速器内部最大的静摩擦滞回。此时 32 个单向静态位姿已经足够精准，没必要强行拉长采点时间。
- **若仅靠电机相电流估算力矩（无 JTS）**：谐波减速器停稳时会残留 `1.5–4 N·m` 依赖最后逼近方向的静摩擦偏置。此时建议采用「20–24 个精选位姿 × 正反双向逼近」取均值 `(τ_+ + τ_-) / 2` 来一阶抵消静摩擦。

参考实现见：[trajectories/generate_7dof_excitation.py](../trajectories/generate_7dof_excitation.py)。

---

## 三、分阶段联合辨识与物理一致性（`M(q) > 0`）约束

### 3.1 刚体动力学线性回归形式

对 7 轴串联机械臂，逆动力学（RNEA）[1] 对每个连杆 `i` 的 10 维惯性参数向量（最小基参数结构见 [2]）是严格线性的：

$$
\pi_i = \begin{bmatrix} m_i,\; m_i c_{ix},\; m_i c_{iy},\; m_i c_{iz},\; I_{xx,i},\; I_{xy,i},\; I_{xz,i},\; I_{yy,i},\; I_{yz,i},\; I_{zz,i} \end{bmatrix}^T
$$

$$
\tau = Y(q, \dot{q}, \ddot{q})\,\pi + \tau_{\text{fric}}(\dot{q})
$$

其中 Stribeck + 粘性摩擦模型 [4] 写为：

$$
\tau_{\text{fric},j}(\dot{q}_j) = \tanh\!\left(\frac{\dot{q}_j}{v_{\varepsilon}}\right)\left[ f_{c,j} + (f_{s,j} - f_{c,j}) \exp\!\left(-\left|\frac{\dot{q}_j}{v_{s,j}}\right|^{\delta}\right) \right] + f_{v,j}\,\dot{q}_j
$$

### 3.2 为什么无约束最小二乘经常毁掉零空间控制？

直接求解无约束最小二乘 `min || Y * π - τ ||²` 时，由于传感器噪声、未建模柔性和部分惯性参数条件数差，求解器几乎必然给出**某些连杆质量为负，或惯量张量不满足正定与三角不等式**的“数学最优解”。

这种模型在纯重力补偿（RNEA）下也许看不出明显异常，但一旦进入笛卡尔阻抗需要用 CRBA 计算 `M(q)` 及其逆 `M(q)^(-1)`，就会出现最小特征值 `λ_min(M(q)) ≤ 0`，导致运算发散或触发保护回退。

### 3.3 伪惯量矩阵 Cholesky 参数化（天然保证 `M(q) > 0`）

根据 Traversaro 等 [5] 与 Wensing 等 [6] 提出的物理一致性刚体参数化理论，一个连杆惯性参数 `π_i` 物理完全一致（质量正、惯量张量正定、满足质量分布非负与三角不等式），**当且仅当**其 4×4 伪惯量矩阵正定：

$$
J_i(\pi_i) = \begin{bmatrix} \Sigma_i & h_i \\ h_i^T & m_i \end{bmatrix} \succ 0, \qquad \Sigma_i = \frac{1}{2}\operatorname{tr}(I_i) E_3 - I_i, \qquad h_i = m_i c_i
$$

因此，只要令每个连杆的伪惯量矩阵用下三角 Cholesky 因子参数化：

$$
J_i = L_i L_i^T, \qquad L_{i,kk} = \exp(\eta_{i,k}) + \epsilon > 0
$$

再反解回 `π_i(L_i)`，就能将原本复杂的半正定规划（SDP）约束转化为**无约束光滑非线性优化**。无论优化停在哪一步，都**绝对保证**：
1. 每个连杆质量 `m_i > 0` 且惯量张量满足物理三角不等式；
2. 任意关节构型 `q` 下，全局质量矩阵 `M(q) > 0` 严格正定，条件数可控；
3. 结合阶段①静态锚定重力项、阶段②锁定 Stribeck 摩擦项、阶段③优化正定惯量与 CAD 先验正则化，既不丢失拟合精度，又彻底杜绝了非物理过拟合。

参考实现见：[identification/dynamics_model.py](../identification/dynamics_model.py) 与 [identification/identify_7dof.py](../identification/identify_7dof.py)。

### 3.4 进阶工程实践：A/B 双链解耦、无偏传感器空间与 Loewner 盒约束 SDP

在具备**输出侧关节力矩传感器（JTS）与电机相电流双测量通道**的 7 轴臂上，进一步将辨识拆分为 **A 链（输出侧刚体动力学）** 与 **B 链（传动/电机侧摩擦与转子惯量）**，可显著提升辨识可解释性与抗噪声能力：

1. **相位一致信号预处理（`identification/signal_preprocessing.py`）**：对编码器位置 `q(t)` 与力矩通道施加完全相同的零相位 Butterworth 低通滤波，直接对滤波后的 `q(t)` 用**四阶中心差分**求 `qd(t)` 与 `qdd(t)`；对周期傅里叶激励执行**多周期同步平均**（降噪 $\sqrt{N_{\text{periods}}}$ 倍且无谐波畸变），并从静止窗口提取每趟 `per-run tare` 消除开机/温漂偏置。
2. **Stage 3A 无偏传感器空间标定**：锚定 CAD 质量先验（±4%），联合辨识有界质心偏移 `c_i`、JTS 刻度/零偏 `(s, o)` 及可选 2-DOF 基座安装倾角 `(r_x, r_y)`（通过精确线性重力基分解 $Y_g(q; g) = g_x Y_{g_x} + g_y Y_{g_y} + g_z Y_{g_z}$ 加速）。关键点在于使用**无偏传感器空间残差** $(s \tau_g + o - \tau_{\text{raw}})/|s_{\text{ref}}|$，彻底规避物理空间残差 $(\tau_{\text{raw}} - o)/s - \tau_g$ 中常见的 `1/s` 刻度膨胀陷阱。
3. **Stage 3B 平行轴先验修正 + 质心伪惯量 Loewner 盒约束 SDP**：当 Stage 3A 更新连杆质心 `c_i` 后，先用平行轴定理将 CAD 原点惯量先验同步平移至新质心（避免旧原点惯量先验反锁质心），再锁定 `(m_i, h_i)` 求解凸 SDP：
   $$0.45\,\Sigma_{C,\text{prior},i} \preceq \Sigma_{C,i} \preceq 2.20\,\Sigma_{C,\text{prior},i}$$
   由 Schur 补定理严格保证 4×4 伪惯量正定且全局 `M(q) > 0`，同时杜绝无界 SPD 优化中惯量贴边至 `1e-5` 的退化现象（若未安装 `cvxpy`，自动回退至纯 NumPy Cholesky-SPD 求解器）。
4. **B 链传动解耦（非对称 Stribeck + 折算转子惯量 `armature`）**：直接构造传动侧力矩 $\tau_{\text{trans}} = \tau_{\text{motor}} - \tau_{\text{JTS,cal}}$，先在恒速扫速段分别拟合正/反向非对称 Stribeck 摩擦，再锁定摩擦参数在动态傅里叶段拟合非负折算转子惯量 `armature >= 0` 与每趟电机偏置。
5. **基参数条件数优化激励轨迹（`--optimize-base`）**：针对 A 链自由惯量列与偏置列的最小基参数子集，以回归矩阵奇异值条件数最小化为目标优化 5 谐波傅里叶系数，通过正交投影严格保证起止零速零加速度（$\sum_k k A_k = 0,\; \sum_k k^2 B_k = 0$），并支持一键生成 `100%/50%` 跨速度解耦验证轨迹。

---

## 四、冗余 7 轴机械臂的笛卡尔阻抗与双臂协同导纳

拿到高精度 `τ_g(q)` 与严格正定的 `M(q)` 后，1 kHz 力矩控制律的结构非常干净：

$$
\tau_{\text{cmd}} = \tau_g(q) + \tau_{\text{ee}} + \tau_{\text{null}} + \tau_{\text{payload}}
$$

### 4.1 末端 6D 阻抗（带速度前馈阻尼与碰撞软化）

基于经典阻抗控制理论 [7] 与冗余力矩控制臂的柔顺框架 [10]，令位置误差 `e_p = p_d - p`，姿态旋转矢量误差 `e_r = Log(R_d R^T)`，合并为 6D 位姿误差 `e_x = [e_p; e_r]`。当机械臂执行连续往复运动（期望末端速度 `ẋ_d ≠ 0`）时，若阻尼项只写 `-D_x J q̇`，会产生严重的稳态速度拖滞；加入速度前馈后写为：

$$
F_{\text{ee}} = \alpha_{\text{coll}}\,K_x\,e_x + D_x\big(\alpha_{\text{coll}}\,\dot{x}_d - J\dot{q}\big), \qquad \tau_{\text{ee}} = J^T F_{\text{ee}}
$$

其中 `alpha_coll ∈ [alpha_min, 1]` 为基于关节力矩外力观测 [9] 的**在线碰撞软化因子**：
- 监测经滤波的净关节外力矩（扣除了已知载荷托举力矩后的无穷范数 `||τ_ext_net||_∞`）；
- 超过软化阈值时，按快衰减时间常数（如 `15–20 ms`）将 `alpha_coll` 平滑拉低至 `0.15–0.25`，末端立即柔顺退让而不硬顶；
- 外力撤除低于滞回恢复阈值后，按慢恢复时间常数（如 `250–350 ms`）平滑复原至 `1.0`，避免碰撞回弹抖动。

### 4.2 动态一致零空间投影（推肘部，末端纹丝不动）

对 7 轴冗余臂，末端 6 自由度之外多出 1 维臂角冗余自由度。采用 Khatib 操作空间动态一致广义逆 [8]：

$$
\Lambda(q) = \big(J M^{-1} J^T + \lambda I_6\big)^{-1}, \qquad \bar{J} = M^{-1} J^T \Lambda
$$

$$
N_{\text{dyn}}^T = I_7 - J^T \bar{J}^T
$$

零空间恢复力矩：

$$
\tau_{\text{null}} = N_{\text{dyn}}^T \big( K_n (q_{\text{ref}} - q) - D_n \dot{q} \big)
$$

容易验证关键动力学解耦性质：

$$
J M^{-1} \tau_{\text{null}} = J M^{-1} (I - J^T \Lambda J M^{-1}) \tau_0 = \big(J M^{-1} - (J M^{-1} J^T) \Lambda J M^{-1}\big) \tau_0 \approx 0
$$

即**零空间力矩在操作空间产生的末端加速度严格为零**。因此可以把任务分成两种实用风格（Profile）：
- **`stiff_ee_free_elbow`（末端高刚度 + 肘部极软零空间）**：适合双臂搬箱、精密装配——人推肘部时整条臂围绕肩-腕轴轻松旋转避让，但末端料箱位姿几乎不动；
- **`whole_arm_soft`（全身柔顺低刚度）**：适合无腕部六维力的柔顺拍手、轻触桌面滑擦、安全人机共融交互。

### 4.3 载荷重力与 3D 腕部力臂前馈（不随碰撞软化衰减）

单臂托举重物（质量 `m_load`，质心在末端系偏移 `r_com`）时，除了竖直向上的托举力 `F_hold = [0, 0, m_load * g]^T`，若负载质心偏离手腕中心（例如 L 型钩爪向前伸出 15–20 cm），还会产生显著的**腕部俯仰/滚转力臂力矩**：

$$
w_{\text{payload}} = \begin{bmatrix} F_{\text{hold}} \\ (R\,r_{\text{com}}) \times F_{\text{hold}} \end{bmatrix}, \qquad \tau_{\text{payload}} = J^T w_{\text{payload}}
$$

工程上必须注意两点：
1. **`τ_payload` 不乘 `alpha_coll`**：即便发生外部碰撞触发末端软化，托举重力的前馈仍必须保持 100%，否则一碰箱子就会瞬间失重坠落；
2. **外力检测必须扣除载荷力矩**：`τ_ext_net = τ_ext - J^T w_payload`，否则重物本身就会被误报为碰撞。

### 4.4 双臂搬运的工程暗坑：为什么要加“共享虚拟负载协同导纳”？

双臂夹持同一个刚性料箱做柔顺搬运时，有一个极易踩中的坑：如果左右臂各自独立对人手推箱子的外力做软化，两只手会产生方向/幅度不一致的偏移，把左右夹持间距撑开，几百毫秒内就会**掉箱**。

解决办法是借鉴双臂对象级协同阻抗/导纳思想 [11, 12]，增加一个极轻量的 **1 kHz 双臂协同导纳外环**（见 [dual_arm_cooperative_admittance.hpp](../cartesian_impedance/cpp/include/redundant_impedance/dual_arm_cooperative_admittance.hpp)）：
1. 用 6D 雅可比最小二乘将左右臂净外力矩解耦为 6D 广义力（同时解出 `F_x, F_y, F_z` 和腕部力矩 `M_x, M_y, M_z`，避免长力臂力矩串扰进平移力估计），求和得到作用在料箱上的总外力 `F_crate`；
2. 经死区过滤后驱动一个共享 3D 虚拟质量-阻尼-弹簧系统：

$$
M_v \ddot{\Delta p}_{\text{coop}} + D_v \dot{\Delta p}_{\text{coop}} + K_v \Delta p_{\text{coop}} = F_{\text{crate}}
$$

3. 将同一个共享偏移 `(Δp_coop, Δv_coop)` **同步叠加到左右两臂的期望位姿与期望速度上**。

这样，外环保证人手推箱子前后左右上下时**双臂作为一个刚体整体柔和退让且间距锁死不掉箱**，内环则保持 `stiff_ee_free_elbow` 让双肘随时可以独立避障——两者正交解耦、互不打架。

---

## 五、开源验证结果与复现说明

本仓库提供纯通用 7 轴合成闭环测试（仅依赖 `numpy` 与 `Eigen3`，无需任何私有硬件或专有仿真模型）。在注入约 15% 惯性偏差、JTS 刻度/零偏、Stribeck 非线性摩擦与 `0.18 N·m` 传感器噪声的合成基准上，`python3 identification/demo_synthetic_identification.py` 的实测对比结果如下：

| 模型 / 方法 | 独立傅里叶验证段平均 RMS (N·m) | 100 组随机位形最小特征值 `λ_min(M(q))` | 全局正定 `M(q) > 0` |
| :--- | :---: | :---: | :---: |
| 仅 CAD 先验（未辨识） | `1.4036` | `+0.002803` | 是（但重力/动态误差大） |
| 传统无约束最小二乘（OLS） | `0.0542` | **`-0.010544`** | **否（出现负特征值，CRBA 失效）** |
| **三段式 + 伪惯量 Cholesky 正定约束** | **`0.0512`** | **`+0.001570`** | **是（100% 物理正定，零空间解耦稳定）** |

- **静态重力拟合残差**：J1–J7 全部落在 `0.061–0.100 N·m`；Stribeck 库仑摩擦 MAE `0.098 N·m`；
- **激励轨迹审计**：3 条 200 Hz 轨迹（32 点静态 + Stribeck 扫速 + 64 s 动态傅里叶）全部零软限位违例，动态段全 7 轴峰值加速度严格落在 `2.81–3.32 rad/s²`；
- **C++17 & Python 笛卡尔阻抗单测**：覆盖动态一致零空间加速度正交性（`||J M^(-1) τ_null|| < 1e-6`）、速度前馈无拖滞跟踪、腕部力臂前馈不误触发软化、碰撞软化滞回及双臂共享 3D 协同导纳收敛性。

> **结语**：具身智能的落地不是用大模型或端到端黑盒去取代底层的物理与控制，而是让**精准的动力学辨识**、**1 kHz 确定性阻抗与安全层**稳稳托住底层物理交互，再把上层自由留给接触技能学习与语义调度。欢迎基于本仓库的代码进行二次实验与交流。

---

## 六、参考文献（References）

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
