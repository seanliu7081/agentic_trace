# Agentic TRACE 系统介绍、理论推导与版本演进

> **阅读结构说明**：本文借鉴学术论文中 *Method* 与 *Discussion / Limitations* 功能分离的写法，分为两个独立部分：
> - **第一部分（第 1–4 节）**：完整、连贯地展开 `agentic_trace` 的总体设计逻辑、理论基础与简洁数学推导、工程实现方法，以及当前所有版本的谱系与区别；行文中不穿插防御性反驳，便于建立整体理解。
> - **第二部分（第 5 节）**：集中进行批判性审查，系统剖析理论局限性、实证反例、替代解释、适用边界与可证伪检验方式，并显式区分**客观事实**、**理论假设**与**待证推测**。

---

## 第一部分：核心理论、系统实现与版本演进

### 1. 总体设计逻辑

`agentic_trace` 是一个面向桌面机器人操作的分层架构（最初由 CP-5 操作框架与无训练轨迹规划服务 `TRACE` 融合构建，并进一步演进出统一接触策略层）。其总体设计逻辑建立在一条第一性原理之上：**将机器人操作中四类时间尺度与误差机制截然不同的子问题，交由各自最擅长的工具负责**。

| 子问题 | 本质特征与自然频率 | 早期纯 VLM 方案的症结 | `agentic_trace` 的职责归属 |
|---|---|---|---|
| **语义规划与决策** | 高层任务分解、物体指代、异常重规划（分钟/阶段级） | 与底层几何测量耦合，反复消耗模型调用 | **System 1（VLM / Astra）**：仅输出无度量的阶段程序、像素指代与命名约束等级 |
| **3D 几何感知与场景记忆** | 毫米级空间重建、遮挡与不确定性量化（秒/帧级） | 模型靠双目 RGB 推算世界坐标，实测中位误差 4 cm | **System 2（Harness，`src/atrace`）**：多视角 RGB-D 射线雕刻 3D 地图 + SAM 3.1 分割 + 实体协方差 |
| **自由空间无碰撞通行** | 连续 $SE(3)$ 避障、姿态约束与整臂动力学校验（百毫秒级） | 仅规划夹爪单点，忽略机械臂与手持物，缺乏安全证书 | **TRACE（`src/traceplan`）**：无训练数值轨迹优化服务，输出带证书与速度管道的定时路径 |
| **物理接触交互** | 毫米级力-位耦合、抓取、放入、推拉门抽屉与旋钮（20–500 Hz） | 接触阶段关闭避障，开环运动与硬编码阈值导致碰撞/早停 | **接触执行层（Harness 局部控制 / 学习型接触策略）**：从接触前停靠点接管最后几厘米的闭环交互 |

围绕这一分工，整个系统受**三条核心架构边界**约束：

1. **单一真相所有权**：Harness 独占场景状态、机器人模型与全部 VLM 调用；TRACE 不调用任何大模型、不含感知或机器人代码，仅读取一份版本化的场景快照（`SceneSnapshot`），并通过回调查询机械臂运动学与整臂碰撞。
2. **证书与快照强绑定**：TRACE 返回的每条轨迹都携带生效条件 `valid_while`（场景版本、手持物体、起始关节角、跟踪管道半径）；执行中一旦场景在管道内变化或跟踪越界，证书立即作废。
3. **停靠点交接边界（Standoff Hand-off）**：TRACE **止步于接触前的安全停靠点（Standoff）**，只负责无接触段（接近、搬运、观察、撤离）；最后几厘米的接触建立、夹爪开合、推拉旋转及结果核验由接触执行层完成。

```mermaid
flowchart LR
    U["任务指令 + 头/腕 RGB-D"] --> S1["System 1 (VLM)<br/>输出阶段程序、像素指代、命名约束等级"]
    U --> PER["System 2 感知与记忆<br/>SAM 3.1 + 1cm 射线雕刻 3D 地图 + 协方差"]
    S1 -->|"无度量阶段程序"| S2["System 2 调度与候选生成<br/>抓取/放置/部件候选 + 安全余量编译"]
    PER -->|"版本化 SceneSnapshot"| TR["TRACE 数值规划服务<br/>无量纲残差程序 -> 退火搜索 -> 证书与重定时"]
    S2 -->|"TraceRequest + 整臂/IK 回调"| TR
    TR -->|"certified 定时轨迹"| EX["受保护自由空间执行<br/>前馈 OSC + StepGuard + 管道检查"]
    TR -->|"conflict / not_certifiable / no_path"| S2
    EX -->|"抵达 Standoff 停靠点"| CT["接触执行层<br/>(几何受控 / LRL / UCS / GCP)"]
    CT -->|"状态更新与结果证据"| PER
    CT -->|"阶段失败/证据账本"| S1
```

---

### 2. 理论基础与简洁数学推导

`agentic_trace` 的数学体系由两部分组成：**自由空间认证轨迹优化（TRACE）**与**接触阶段柔顺控制、力矩观测与策略优化（Guard / UCS / GCP）**。

#### 2.1 $SE(3)$ 切空间偏移 B 样条参数化

为将刚体位姿轨迹优化转化为低维无约束连续优化问题（18–60 维），TRACE 采用 $K$ 个控制位姿 $(p_k, \phi_k)$ 与 clamped uniform 三次 B 样条基 $B_k(t)$（$t \in [0,1]$）表示末端轨迹 $T(t;\theta) = (R(t), p(t))$：

$$
p(t) = \sum_{k=1}^{K} B_k(t)\, p_k, \qquad R(t) = R_{\mathrm{ref}}(t)\,\mathrm{Exp}\!\left(\sum_{k=1}^{K} B_k(t)\,\phi_k\right)
$$

其中参考旋转为起止姿态间的 $SO(3)$ 最短测地线 $R_{\mathrm{ref}}(t) = R_0\,\mathrm{Exp}\!\big(t\,\mathrm{Log}(R_0^\top R_g)\big)$，起点固定为 $p_1 = p_0, \phi_1 = 0$（终点给定时同理固定），优化变量为自由控制点拼成的实向量 $\theta = (p_{\text{free}}, \phi_{\text{free}}) \in \mathbb{R}^{6 n_{\text{ctrl}}}$。该表示具有三项关键解析性质：

1. **测地线直线精确嵌入**：令 $p_k$ 取起止线段在 Greville 节点处的插值且 $\phi_k = 0$，由 B 样条仿射不变性即得精确直线测地线，构成零成本的快速路径（Fast Path）初值。
2. **切空间奇点免疫**：由非负性与单位分解性（$B_k(t) \ge 0,\ \sum_k B_k(t) = 1$）及三角不等式，有
   $$
   \left\|\sum_{k=1}^{K} B_k(t)\,\phi_k\right\| \le \sum_{k=1}^{K} B_k(t)\,\|\phi_k\| \le \max_{k} \|\phi_k\| \le \phi_{\max} = 2.5 < \pi
   $$
   将指数映射严格约束在单射域内，避免 $SO(3)$ 在 $\pi$ 处的割迹奇点。
3. **无损多分辨率细化**：节点向量在序列 $K \in \{4, 5, 7, 11\}$ 上严格嵌套；经 Boehm 节点插入矩阵 $A_{K\to K'}$ 映射控制点后，$p(t)$ 与 $\phi(t)$ 逐点恒等，实现退火层级间的零损失升维。

#### 2.2 容差无量纲残差程序与耦合退火增广拉格朗日目标

系统将目标位姿、感知避障与语言指令统一编译为**带容差类型的残差词条**：

$$
c_i = \big(r_i,\ \sigma_i,\ \text{shape}_i,\ \text{role}_i,\ \text{scope}_i,\ \kappa_i,\ \text{src}_i\big)
$$

其中 $r_i(t;\theta)$ 为物理量残差（单位为 m 或 rad），$\sigma_i > 0$ 为同量纲容差，$\text{role}_i \in \{\texttt{safety}, \texttt{require}, \texttt{prefer}\}$，$\kappa_i \in (0, 1]$ 为置信度。定义无量纲符号残差 $u_{ij} = r_i(t_j;\theta)/\sigma_i$ 与无量纲违背度：

$$
v_{ij} = \begin{cases}
\|r_i(t_j;\theta)\| / \sigma_i, & \text{shape}_i = \texttt{eq} \\
\max\!\big(0,\ r_i(t_j;\theta)\big) / \sigma_i, & \text{shape}_i = \texttt{ineq}
\end{cases}
$$

由此，不同物理量（米、弧度）与不同来源的约束被映射到同一尺度：**$v_{ij} \le 1$ 统一代表“满足容差”**。

在第 $l \in \{0,1,2,3\}$ 级退火中，容差膨胀 $s_l$、障碍物 SDF 高斯模糊宽度 $\beta_l$、样条控制点数 $K_l$ 与惩罚系数 $\mu_l$ 同步耦合演进：$(s_l, \beta_l, K_l, \mu_l) \in \{(8, 8\text{ cm}, 4, 1) \to (4, 4\text{ cm}, 5, 4) \to (2, 2\text{ cm}, 7, 16) \to (1, 0, 11, 64)\}$。第 $l$ 级目标函数为：

$$
J_l(\theta) = \sum_{i \in \text{prefer}} \frac{\kappa_i}{|T_i|} \sum_{j \in T_i} \rho_i\!\left(\frac{v_{ij}^2}{s_l^2}\right) + \sum_{i \in \text{safety}\cup\text{require}} \frac{1}{|T_i|} \sum_{j \in T_i} \psi\!\left(\frac{u_{ij}}{s_l};\,\lambda_{ij},\,\mu_l\right)
$$

其中软项采用 Huber 鲁棒核 $\rho(x) = \mathbb{I}_{x\le 1} x + \mathbb{I}_{x>1}(2\sqrt{x}-1)$（平滑正则项取恒等），硬项采用增广拉格朗日函数（AL）及对偶乘子更新：

$$
\psi_{\texttt{eq}}(u;\lambda,\mu) = \lambda^\top u + \frac{\mu}{2}\|u\|^2,\quad \lambda \leftarrow \lambda + \mu u
$$

$$
\psi_{\texttt{ineq}}(u;\lambda,\mu) = \frac{1}{2\mu}\Big(\max(0,\,\lambda + \mu u)^2 - \lambda^2\Big),\quad \lambda \leftarrow \max(0,\,\lambda + \mu u)
$$

**概率解释**：忽略常数项后，$p(\theta) \propto \exp(-J(\theta))$ 对应独立高斯/鲁棒专家乘积（Product of Experts），$\sigma_i$ 即各专家的标准差，最小化 $J$ 等价于轨迹上的最大后验估计（MAP）。

#### 2.3 非对称感知不确定性融合、余量阶梯与速度重定时

设目标或障碍实体的 3D 位置协方差为 $\Sigma_i$，其在相关子空间上的最大方向标准差为 $s_d = \sqrt{\lambda_{\max}(\Sigma_i)}$：

1. **非对称融合（Asymmetric Fusion）**：
   - **吸引项（Attract，拉向感知目标）**：放松搜索容差以防对噪声目标过拟合，由独立高斯误差卷积得
     $$\tilde{\sigma}_i^2 = \sigma_i^2 + \lambda_{\max}(\Sigma_i)$$
   - **排斥项（Repel，远离感知障碍）**：按高斯单侧 $95\%$ 机会约束（$z_\delta = 1.64$）收紧安全余量：
     $$\tilde{m}_i = m_i + z_\delta \sqrt{\lambda_{\max}(\Sigma_i)}$$
   - **可认证性判据**：最终认证仍按原始 $\sigma_i$ 评估；当 $s_d > \sigma_i$ 时，标记为 `not_certifiable`，驱动系统主动凑近观察以缩小 $\Sigma_i$。

2. **自动停靠距离（Auto Standoff）与侧向窗口校验**：
   沿单位接近轴 $a$，停靠点退回到 $p_{\text{standoff}} = p_c - d\,a$，其中
   $$
   d = \mathrm{clip}\!\Big(z_\delta\sqrt{a^\top \Sigma a} + r_{\text{tube}}(v_{\min}) + m_{\text{guard,finger}} + 0.005,\ 0.02,\ 0.10\Big)\ \text{(m)}
   $$
   在垂直于 $a$ 的平面（投影阵 $P = I - aa^\top$）上，若 $z_\delta\sqrt{\lambda_{\max}(P\Sigma P)} + r_{\text{tube}}(v_{\min}) > w_{\text{lat}}$，则侧向精度不足以认证，触发重看（当达到感知下限时则交由接触闭环消化）。

3. **余量阶梯（Margin Ladder）与间隙感知重定时（Retiming）**：
   - TRACE 规划安全余量设定为 $m_{\text{plan}} = m_{\text{guard}} + r_{\text{tube}}(v_{\min}) + m_{\text{perc}}$，而运行时急停守卫 `StepGuard` 仅在 $m_{\text{guard}}$ 处触发。
   - 跟踪误差管道随线速度 $v$ 与角速度 $\omega$ 线性增长（耦合 OSC 旋转也会引入平移漂移）：
     $$r_{\text{tube}}(v, \omega) = r_0 + k_v v + k_\omega \omega \qquad (\text{默认：}0.004 + 0.022\,v + 0.003\,\omega\ \text{m})$$
   - 设认证后逐点可用间隙裕度为 $\mathrm{slack}_k = \mathrm{clearance}_k - m_{\text{guard}} - m_{\text{perc}}$，为保证 $r_{\text{tube}} \le \mathrm{slack}$，局部速度上界由下式反解（令 $\kappa_s = d\theta/ds$ 为单位弧长转角率）：
     $$v_{\text{cap},k} = \min\!\left(v_{\max},\ \frac{\mathrm{slack}_k - r_0}{k_v + k_\omega \kappa_s},\ \frac{\omega_{\text{seg},k}}{\kappa_s}\right)$$
   - 在起止静止条件下，利用累积能量势 $U_k = \sum_{j<k} 2 a_{\max} \Delta s_j$ 做解析前向与后向扫掠，得到满足加减速约束的时间最优速度剖面：
     $$v_{\text{fwd},k}^2 = \min_{j \le k}\big(v_{\text{cap},j}^2 + U_k - U_j\big), \qquad v_k^2 = \min_{j \ge k}\big(v_{\text{fwd},j}^2 + U_j - U_k\big)$$

#### 2.4 平滑先验探索-利用搜索与冲突报价

在每个退火层级，TRACE 对多条空间多样种子先探索（默认 MPPI）后利用（默认 L-BFGS）：

- **STOMP 平滑高斯先验**：设 $D$ 为控制点间的二阶差分算子（三对角 $(1, -2, 1)$），采样扰动服从
  $$\epsilon_m \sim \mathcal{N}\!\Big(0,\ \alpha_l^2 (D^\top D + \varepsilon I)^{-1}\Big)$$
  使随机扰动在端点自然衰减并保持曲线平滑。
- **尺度不变 MPPI 更新**：因不同退火层级目标值跨数量级，温度按批内离散度自适应缩放 $\tau' = \tau(\mathrm{median}(J) - \min J)$：
  $$\theta \leftarrow \sum_m w_m \theta_m, \qquad w_m = \frac{\exp\!\big(-(J_m - \min J)/\tau'\big)}{\sum_k \exp\!\big(-(J_k - \min J)/\tau'\big)}$$
- **留一法冲突诊断（Leave-One-Out Quote）**：若搜索后无轨迹通过认证，按违背度与乘子大小选出前 3 个 `require` 词条，逐一降级为 `prefer` 并热启动重解最后一级；若其余约束可行，则输出使该词条成立的最小物理松弛值 $p_{\text{needed}} = p_0 + \mathrm{sign}\cdot\max_t r(t)$。

#### 2.5 接触阶段动力学预测、柔顺控制与无腕力传感器观测

1. **耦合 OSC 一步预测接触检测（`ContactDetector`）**：
   操作空间控制器满足耦合二阶动力学 $\ddot{x} = A(q)\big(k_p(x_{\text{cmd}} - x) - k_d\dot{x}\big) + \dot{J}\dot{q}$。将 $\dot{J}\dot{q}$ 吸收为指令偏移 $s_h = (A^{-1}\dot{J}\dot{q})/k_p$，解析离散预测下一拍末端位置 $p_{\text{pred}}$，沿预期步进方向 $u = (p_{\text{pred}} - p_0)/\|p_{\text{pred}} - p_0\|$ 投影残差 $e = (p_{\text{pred}} - p_{\text{meas}})^\top u$。自由运动下 $e$ 在亚毫米级，接触受阻时 1–2 步内即显著超出自适应噪声门限 $\max(e_{\min}, 4\sigma_{\text{free}})$。

2. **泄漏限幅柔顺积分器（Leaky-PLAI，UCS / GCP）**：
   以 20 Hz 接收策略输出的末端局部增量 $(\Delta p_t, \Delta r_t)$ 与柔顺系数 $\alpha_t \in [0.30, 1.00]$，对前一步滞后量按泄漏率 $\gamma = 0.975$（时间常数 $\approx 1.97\text{ s}$）衰减并按 $e_{\max}(\alpha) = 4 + 10\frac{\alpha - 0.3}{0.7}\text{ mm}$ 限幅：
   $$
   p_{\text{des}}^{(t)} = p_t + \mathrm{clip}_{e_{\max}(\alpha_t)}\!\Big(\gamma\,(p_{\text{des}}^{(t-1)} - p_t) + R_t \Delta p_t\Big)
   $$
   同步将内环 500 Hz OSC 刚度缩放为 $k_p(\alpha_t) = \alpha_t k_{p,\text{nom}}$（临界阻尼 $k_d = 2\sqrt{k_p}$），从控制律层面将稳态接触力与穿透深度同时上界化。

3. **无腕部 F/T 传感器的关节力矩残差估计（`JointTorqueObserver`，GCP）**：
   针对标准 6-DoF PiPER-X 无腕部六维力传感器的硬件约束，利用关节电机电流折算力矩 $\tau_{\text{meas}}$ 扣除自由运动动力学前馈 $\hat{\tau}_{\text{free}}(q,\dot{q})$，并在交接瞬间去皮 $\Delta\tau_0$ 以抵消工具/负载重力静差：
   $$
   r = \tau_{\text{meas}} - \hat{\tau}_{\text{free}}(q,\dot{q}) - \Delta\tau_0
   $$
   通过阻尼最小二乘（DLS）雅可比伪逆映射为末端外力旋量，并辅以归一化最大关节力矩比与拟合残差范数：
   $$
   \hat{w}_{\text{ext}} = (J J^\top + \lambda^2 I_6)^{-1} J r, \qquad \eta_{\max} = \max_j \frac{|r_j|}{\tau_{\max,j}}, \qquad r_{\text{link}} = \|r - J^\top \hat{w}_{\text{ext}}\|_2
   $$
   输出固定 8 维表征 $[\,R_e^\top \hat{f}_{\text{ext}},\ R_e^\top \hat{m}_{\text{ext}},\ \eta_{\max},\ r_{\text{link}}\,] \in \mathbb{R}^8$，使 7-DoF Panda 仿真与 6-DoF PiPER-X 共享同一策略输入接口。

4. **非对称 PPO + 平衡模仿 + 反事实目标条件优化（`train_gcp.py`）**：
   Actor 仅消费真实机器人可得的局部点云与本体历史，Critic 额外读取 16 维特权物理状态计算 GAE 优势。由于动作经 $\tanh$ 压限，利用双射变换雅可比在 $\pi_\theta/\pi_{\text{old}}$ 比值中精确相消的性质，直接在未压限高斯空间计算 PPO 截断目标；同时结合按物理阶段逆频加权的模仿损失 $\mathcal{L}_{\text{im}}$，并在同一物理状态下构造替代目标 $g'$ 施加**反事实一致性损失**：
   $$
   \mathcal{L}_{\text{cf}} = \mathcal{L}_{\text{im}}(\hat{a}', a'^\star) + \frac{1}{2}\big\|(\hat{a}' - \hat{a}) - (a'^\star - a^\star)\big\|_2^2
   $$
   强制策略输出的动作变化量随目标指令变化而改变。

---

### 3. 具体实现方法

代码库按职责划分为三个清晰模块（`src/traceplan/`、`src/atrace/`、`src/lrl_train/`）与共享契约 `src/contact_contracts.py`：

#### 3.1 `src/traceplan/`：独立数值规划内核（零依赖 Harness）

- **统一契约（`contract.py`, `service.py`）**：单入口 `TraceService.plan(request, snapshot, arm_check, ik_check) -> TraceResponse`。每条请求记录随机种子，并持久化 `trace.jsonl`、`req_<id>.pkl` 与 `snapshots/v<version>.npz`，支持零模型成本的离线回放与指标审计（`scripts/trace_replay.py`, `scripts/trace_measures.py`）。
- **GPU 场景场与精确近场（`scene.py`）**：从 `SceneSnapshot` 的占据/未知体素在 GPU 上构建有符号距离场（SDF）及多尺度高斯模糊副本（$\beta \in \{8, 4, 2, 0\}\text{ cm}$），供可微三线性采样；最终认证改用 Harness 传入的精确近场距离回调（`exact_distance`）。
- **执行流水线**：
  1. **编译与 5 项程序自检（`program.py`）**：自动计算 Standoff 与不确定性融合，随后在毫秒级完成 5 项数值检验——语法与权限 Lint（禁止语言生成 `safety` 词条）、量纲范围检查、$\theta$-依赖性检验（防静态物体间无效项）、刚体 $SE(2)$ 坐标不变性检验（防硬编码世界坐标）、起点可行性检验。不通过直接返回 `program_error`。
  2. **终点筛选与 Fast Path（`search.py`, `certify.py`）**：筛除不可达或穿透终点，优先认证直线测地线；通过则直接返回（实际运行中 Fast Path 覆盖约 52% 请求、79% 成功认证）。
  3. **多样化种子与耦合退火（`search.py`, `solvers.py`, `objective.py`）**：Fast Path 失败后，结合直线种子、粗栅格多样化惩罚 A* 路径与 CP-5 关节空间种子，在 4 级退火上交替运行 MPPI 与 L-BFGS，每级保留较优半数种子并精确插入样条节点。
  4. **整臂认证与重定时（`certify.py`, `retime.py`）**：在 128 个稠密采样点上校验全部硬词条（$v_{\max} \le 1$）、调用 Harness 沿路径推演控制器冗余分解（`ControllerModel.rollout`）校验整臂碰撞/关节限位/连续性，最后依间隙重定时为 50 ms 控制序列。
  5. **诊断（`diagnose.py`）**：认证全败时依次尝试留一法冲突报价（`conflict`）与感知不足判定（`not_certifiable`），否则诚实返回 `no_path`。

#### 3.2 `src/atrace/`：Harness 感知、调度、执行与恢复

- **并发启动与语义编译（`harness.py`, `program.py`, `llm.py`）**：首帧拍摄后异步发起 `PROGRAM` 请求，同时机械臂用腕部相机对桌面上方点簇进行多视角巡视；程序返回后将模型选定的原始头相机像素与巡视几何对齐接地（Grounding）。
- **多视角 3D 记忆（`segment.py`, `perception.py`, `snapshot.py`）**：SAM 3.1 结合像素种子分割目标，过滤机器人掩码并反投影深度；`SceneMap` 维护 1 cm 三态体素（`FREE / OCC / UNKNOWN`）与高精表面点云，自动估计桌面高度并导出实体协方差（有腕部近看取 3 mm，无近看与 6 mm 正交合成约 6.7 mm）。
- **约束编译与四态反应（`levels.py`, `tracemotion.py`）**：Harness 查表将模型词汇（`tilt_limit`、`clearance`、`approach`）编译为物理容差，并强制注入自身安全词条（手掌/手指/连杆/手持物避障、桌面、可达半径、未知空间）。根据 TRACE 返回执行确定性反应：`certified` $\to$ 校验快照一致性后执行；`conflict` $\to$ 若落在预先允许的 `relax_to` 内则无模型调用自动松弛，否则携报价上报 `REPAIR`；`not_certifiable` $\to$ 主动视角重看（最多 2 次）；`no_path` $\to$ 切换下一候选；`program_error` $\to$ 剔除异常语言项并记录。
- **高精执行与安全守卫（`body.py`, `motion.py`, `guard.py`）**：`run_timed` 使用耦合 OSC 模型逆前馈与零空间姿态前馈 $q_{\text{cmd}} = q + (\ddot{q} + k_{d,\text{null}}\dot{q})/k_{p,\text{null}}$，将直线跟踪误差从 8–12 mm 压至 0.4–1.0 mm；每拍并行运行 `StepGuard`、管道越界检测、掉物检测与 `ContactDetector`。

#### 3.3 `src/lrl_train/`：高速仿真与通用接触策略训练栈

- **零差距 C++ 500 Hz 步进器（`_fast_osc.cpp`, `fast_sim.py`）**：绕开 Python/robosuite 每物理步双 `mj_forward` 开销，直接在 C++ 内联执行 25 步 2 ms 物理子步与 500 Hz OSC 及逐子步穿透扫描，与 robosuite 1.4.1 单步误差 $< 3\times 10^{-17}$、40 步 $< 3.4\times 10^{-7}$；128 进程盲步进达 28.3k 控步/秒，96 进程双目 $96\times 96$ EGL 深度渲染 + 视觉 PPO 实测 641.4 物理步/秒。
- **纯程序化训练生态与严格隔离（`scenes.py`, `ucs_scenes.py`, `gcp_env.py`）**：程序化生成多抽屉柜、四向铰链门、旋钮、侧开口腔体、悬挑容器与桌面物体，随机化质量/阻尼/摩擦/控制器增益与 D9 深度噪声 + 关节换向库仑静摩擦噪声；严格隔离测试与保留场景布局。
- **无标签参考系深度追踪与单阶段策略（`gcp.py`, `gcp_tracking.py`, `gcp_entry.py`, `train_gcp.py`）**：
  - `MultiHypothesisEntrySampler` 在 $\le 8\text{ cm}$ 球壳采样入口，验证接近段 + 4 cm 探查段 + 多运动假设（平移/铰链圆弧/自转/插入通道）的整段 IK 与防碰，且确保接触点位于腕部相机视野内；
  - `ReferenceDepthTracker` 在交接帧截取一次目标模板后，全程基于**无标签实时深度**与螺距法向可观度加权配准追踪静态参考系下的剩余目标进度；
  - `UniversalContactPolicy`（928,648 参数）由双组 PointNet（384 场景点 + 128 冻结手持物点）、16 维目标/运动学头编码器与 $12\times 36$ 历史编码器融合为 384 维特征，输出 8 维连续动作（6D 增量 + $\alpha$ + 连续夹爪宽度），并经 BC 预热 $\to$ DAgger $\to$ 非对称 PPO + 50% 阶段快照重启（Staged Reset）联合训练。

---

### 4. 目前有哪些版本？各个版本的介绍与区别

`agentic_trace` 的版本体系沿两个正交维度展开：**自由空间运动后端（`--motion`）**与**接触/放置阶段演进代际（`--placement` 及最新开发中的 `GCP`）**，外加 `v2` 上的安全余量消融档位（`--safety`）。

#### 4.1 运动规划后端对照开关（`--motion`）

- **`cp5`**：原始 CP-5 关节空间规划器（直连 / 抬升 / RRT-Connect）与固定 10 cm 预姿态，用作 A/B 基线。
- **`v0`**：走 TRACE 契约、认证与重定时管线，但关闭多尺度退火搜索，仅认证直线与 CP-5 提供的路径种子。
- **`trace`（默认）**：完整 TRACE 数值服务（Fast Path + 多样化种子 + 耦合退火 MPPI/L-BFGS + 冲突诊断）。

#### 4.2 接触与放置阶段的七个演进版本

按时间与架构演进顺序，系统目前存在 **7 个明确版本**（其中前 6 个已接入 `run_episode.py --placement`，第 7 个 `GCP` 为最新一代在研版本）：

1. **`ladder`（V1，默认基准版，2026-11-22）**
   - **机制**：CP-5 + TRACE 首次完整集成。放置采用三级余量阶梯几何规划器（Tier 0/1/2）与 2.5D 堆叠支撑检测，依据指令动词（`drop` / `place`）区分投放与精细放置；铰接部件采用几何平面拟合 + 开环位移/力阈值推拉。
   - **特点与结果**：安全余量保守，所有候选不满足几何约束即拒绝（`no_feasible_placement`）；早期动词批次 13/30 成功，失败中 29/42 源于无可行放置候选。

2. **`v1`（V1.5，软排序放置版，2026-11-22）**
   - **机制**：在 `ladder` 基础上新增 Tier 3（“排序而非拒绝”）：允许手与手持物以零余量接近目标容器/治具，由 4 N 接触保护终止下降，不再因目标侧几何拒绝放置候选。
   - **特点与结果**：仍受限于纯垂直入场与顶视几何假设，在困难子集 `t03 + t06`（20 局）中为 0/20。

3. **`v2`（V2，S1 视觉指点放置版，2026-11-22/23；附 `--safety default | surgical | relaxed`）**
   - **机制**：移除复杂几何放置规划器，采用“视觉指点 + 接触停止 + 视觉验收”机制：S1 在头相机图上直接给出落点像素与朝向（`place_pose`）$\to$ TRACE 移至正上方 $\to$ 垂直下降遇阻即松手 $\to$ S1 审图验收（`place_look`），最多重试 4 次。
   - **特点与结果**：**目前唯一跑完 Libero10-Collision 全量 100 局的版本**，达 **65/100**（用户规则无碰撞成功 57/100，成功局均值 177.0 s / 4.0 次调用），0 次修复局 50/50。但暴露出 t09 侧开口 0/10、t03 关抽屉 4/10、无条件松手悬空早放、释放后重分割丢物体等核心短板。
   - **安全档位消融（`safety.py`，2026-11-27）**：在 8 局开发集上对比 `default`（4/8）、`surgical`（仅修窄物闭合窗与微调感知余量，2/8）与 `relaxed`（全面放松 7 层安全阈值，1/8），证实单纯放松安全阈值无法解决接触失败。

4. **`unified`（V3，纯几何统一接触阶段版，2026-11-23/24，`CONTACT_STAGE_PLAN.md` M1–M4）**
   - **机制**：在 `contact.py` 中重构纯几何统一接触架构——S2 与 TRACE 共用同一端检验、自由空间跨重建记忆、容器设为 2 cm 中空壳体、引入期望接触窗口释放门、任意方向侧抓与水平/斜向滑入搜索、抓前前瞻（look-ahead）、D3 台面重抓与 D4 自动推开阻挡部件。
   - **特点与结果**：虽在 `t09 ep008` 首次打通端到端水平侧滑入，但在 `t03 + t04 + t09` 30 局批量测试中仅得 **6/30**（t04 6/10，t03 0/10，t09 0/10），低于 `v2` 同批的 10/30，平均耗时涨至 490.9 s。这一反差直接证明纯手工几何规则链已达收益拐点，推动项目转向学习型接触层。

5. **`lrl`（V4，轻量残差 RL 接触层，2026-11-25/26，`LRL_PLAN.md` M0 / M1 / M1E）**
   - **机制**：基于 `v2` 框架，通过 `--lrl-parts skill,policy,detector` 按模块替换接触阶段：
     - **M1**：在手工基础运动律上叠加 20 Hz 盲态（本体 + 腕部 F/T）残差 PPO 策略（`move_part`, 0.3M 参数）与 1D-CNN 结果检测器（0.2M 参数）。
     - **M1E（已暂停）**：取消基础律，改为从部件 10–20 cm 外由策略自主选接触点，走特权教师（BC + PPO）$\to$ 深度学生（DAgger）路线。
   - **特点与结果**：M1 阶段门 G1 全部未达标（盲残差策略多项低于基础律；检测器域迁移失效，23 个真成功中仅判对 3 个）；M1E 教师脚本在起始区因运动学受限仅 39%、BC 克隆 22%、纯 RL 10%，于 11-26 暂停并重构。

6. **`ucs`（V5，统一接触技能版，2026-11-26/27，`ucs*.py`）**
   - **机制**：针对 `lrl` 失败原因重构四项基础设施并接入 Harness：
     1. `WholeStrokeSampler`：在 $\le 5.5\text{ cm}$ 交接前验证整段推/拉/转/插入螺旋行程的连续 IK、圆柱把手滚动松弛与防碰；
     2. `LeakyPLAICompliantController` + `OnlineScrewTracker`：低刚度柔顺控制 + 在线位移切向追踪，**移除策略 `done` 动作**；
     3. 温度标定 1D-CNN 结果检测器 `detector_ucs.pt` + 冻结形状 ICP `ObjectPermanenceStore`；
     4. C++ 500 Hz `_fast_osc.so` 训练加速。
   - **特点与结果**：G0 验证柔顺穿透 P95 仅 0.092 mm；但 G1 1,959 局未见机构评测中，残差策略整体 42.1% 仍低于螺距柔顺基础律 49.2%，故 Harness 默认以 `--ucs-use-actor=False` 运行（即基础柔顺律 + 整行程采样 + 检测器）。开发探针 r3 得 6/8，9 局扩展覆盖集得 3/9。

7. **`GCP`（V6，通用无腕力接触策略，2026-11-27/28，`GENERAL_CONTACT_POLICY_PLAN.md` Rev 3，当前开发中）**
   - **机制**：面向真机 6-DoF AgileX PiPER-X 彻底重构的**单阶段统一视觉-本体接触策略（`UniversalContactPolicy`, 928,648 参数）**，用同一网络与同一 `ContactContract` 覆盖全部 5 类接触家族（`pick`, `place/insert`, `push/pull`, `turn`, `planar_push`）：
     - **彻底禁绝腕部 F/T**：调用 `robot.wrench()` 抛出 `RuntimeError`，改用去皮关节力矩残差 DLS 投影 + 局部双目深度点云（384 场景点 + 128 手持物点）+ 16 维静态参考系目标头；
     - **8 维连续动作含连续夹爪宽度**：允许单阶段策略自发完成预张、闭合、滑脱后重开重抓、旋钮换手与窄腔半开释放；
     - **修复 4 类静默代码缺陷**（隐藏力传感泄露、漏检手持物碰撞、奖励/评测阈值失配、手位移误报完成与 LIBERO 悬空提前判胜）。
   - **当前状态（截至 2026-11-28）**：**尚未接入 `Harness` / `run_episode.py`**；Step 0 接口与标签审计（50/50）、96 进程视觉 PPO 吞吐（641.4 物理步/秒）以及 5 类参考系深度追踪与入口基准验收（`gcp_all5_general_20261128/acceptance.json`）均已通过；Step 1A 门+抽屉冒烟测试部分通过、整体未过门槛（40° 开门 88%、下层关抽屉 88% 且 P95 穿透 0.000 mm、15° 隔离滑脱重抓 74% 通过；75° 开门 62% 与全流程滑脱 48% 未过）；Step 1B 全 5 类视觉 PPO 试训（`gcp_all5_pilot_20261128T165345Z`，72 worker，GPU 0–2）正在运行中。

#### 4.3 各版本核心区别对照表

| 版本 | CLI 入口 | 自由空间 | 接触阶段核心机制 | 接触期传感器 | 覆盖接触类型 | 接入 Harness | 代表性实证结果 |
|---|---|---|---|---|---|---|---|
| **CP-5 / v0** | `--motion cp5\|v0` | RRT / 仅认证种子 | 固定 10 cm pre-pose + 几何规则 | RGB-D + 腕力 | 抓/放/部分部件 | 是 | 对照基线（t00 ep000: 1118 步 vs TRACE 815 步） |
| **ladder (V1)** | `--placement ladder` | TRACE | 三级余量阶梯几何放置 + 动词分流 | RGB-D + 腕力 | 垂直抓放 + 开环推拉 | 是（默认） | 动词批 13/30；29/42 阶段失败为无可行放置 |
| **v1 (V1.5)** | `--placement v1` | TRACE | `ladder` + Tier 3 目标侧零余量排序 | RGB-D + 腕力 | 垂直抓放 + 开环推拉 | 是 | `t03+t06` 0/20（仍受限于垂直入场） |
| **v2 (V2)** | `--placement v2` | TRACE | S1 指点像素 $\to$ 垂直遇阻即放 $\to$ S1 审图 | RGB-D + 腕力 | 垂直抓放 + 开环推拉 | 是 | **Libero10 全量 65/100**（用户无碰 57/100，t09 0/10） |
| **unified (V3)** | `--placement unified` | TRACE | 纯几何大一统：中空地图、期望接触门、侧滑入、前瞻/重抓 | RGB-D + 腕力 | 垂直 + 侧入 + 推拉 | 是 | `t03+t04+t09` **6/30**（低于 `v2` 10/30，均值 491 s） |
| **lrl (V4)** | `--placement lrl` | TRACE | M1 盲态残差 PPO + 1D-CNN 检测器；M1E 教师-学生 | 本体 + 腕力（M1E 加深度） | 部件推/拉/转（试点） | 是（M1） | M1 G1 未过（dev 18/33，低于基础律 20/33）；M1E 暂停 |
| **ucs (V5)** | `--placement ucs` | TRACE | 整行程螺旋采样 + Leaky-PLAI + 标定检测器 + 物体持久库 | 本体 + 腕力 | 推/拉/转/腔插/悬挑放 | 是 | G0 穿透 0.092 mm；G1 策略 42.1% < 基础律 49.2%；dev 覆盖 3/9 |
| **GCP (V6)** | 训练/评测独立入口 | TRACE（规划接口） | 单阶段 5 类统一视觉-本体策略 + 关节力矩残差 + 无标签追踪 | **无腕力**；双目深度 + 本体 + $\Delta\tau$ | `pick`/`place`/`push_pull`/`turn`/`planar_push` | **否（待接）** | Step 1A 40°/抽屉 88% 通过，75° 62% 未过；Step 1B 全 5 类试训中 |

---

## 第二部分：批判性审查、局限性、适用边界与现实检验

在完整建立上述理论框架与演进脉络之后，本节将目光转向审查与辨伪：哪些是经日志证实的**客观事实**，哪些只是建模层面的**理论假设**，哪些仍停留在未证实的**推测**；以及实证数据已经给出了哪些尖锐反例。

### 5.1 客观事实、理论假设与待证推测的边界划分

| 认识论类别 | 具体条目 | 依据与位置 |
|---|---|---|
| **客观事实（代码与实验已证实）** | 1. TRACE Fast Path 覆盖 52%–79% 认证请求，并在 `e2e_t00_ep000_trace4` 将控制步数较 CP-5 减少 27%（1118 $\to$ 815）、零守卫急停。<br>2. `v2` 全量 65/100 中至少 58 局在物体仍在手中悬于目标上方时即触发 LIBERO 判胜提前终止，完整释放并落位仅在极少数成功局中真正运行。<br>3. 增加复杂手工几何约束的 `unified` 在 `t03/t04/t09` 上由 `v2` 的 10/30 跌至 6/30。<br>4. 在 `lrl` M1、`lrl` M1E 与 `ucs` G1 三轮独立实验中，学习型接触策略均低于同起点的柔顺基础控制律。<br>5. `GCP` Step 1A 交付权重在抽屉测试中遮蔽 $\Delta\tau$ 与在线深度后，成功率仍为 44/50（88.0%），与完整输入完全相同。<br>6. `GCP` 尚未接入 `Harness`；Step 1B 全 5 类试训正在运行，尚无未见机构盲测结果。 | `README.md`；`CONTACT_STAGE_PLAN.md:67`；`eval_d1337c7d`；`gate1_results.json`；`gcp_step0_step1a_delivery_20261127/README.md:19`；`harness.py:98` |
| **理论假设（建模理想化）** | 1. **高斯各向同性感知协方差假设**：`snapshot.py` 将实体协方差简化为二值对角阵（有腕部近看 3 mm，否则 6.7 mm），而非真实深度/分割后验。<br>2. **准静态与刚性附着假设**：TRACE 不建模接触动力学、惯性摆动与手内滑动，假设物体与夹爪刚性固连。<br>3. **局部静态世界假设**：证书有效期假设场景在跟踪管道内不发生未观测变化。<br>4. **仿真-真机控制器等价假设**：假定 Panda 500 Hz `OSC_POSE` 加库仑换向噪声能代表 6-DoF PiPER-X `move_mit` 的真实接触顺应性与电流力矩分辨率。 | `snapshot.py`；`TRACE_method.md §2, §5.5`；`GENERAL_CONTACT_POLICY_PLAN.md §1.2, §2.3` |
| **推测 / 待证假说（尚未被实验证实）** | 1. 单阶段 0.9M 参数 `UniversalContactPolicy` 能在零 LIBERO 机构入训条件下，于全部 5 类未见机构上达到 $\ge 80\%$ 无条件成功率并领先基础律 $\ge +15$ 个百分点。<br>2. 彻底去除腕部 F/T 后，仅凭双目深度与关节电流残差 $\Delta\tau$ 能在真实 6-DoF PiPER-X 上完成高精度接触操作与卡滞识别。<br>3. `TRACE` 的非线性多尺度搜索（MPPI + L-BFGS）在真实复杂避障中显著优于更轻量的局部平滑器或采样规划器（合成基准 S1–S6 已饱和，10/12 求解器对均为 18/18）。 | `GENERAL_CONTACT_POLICY_PLAN.md §3`；`README.md:21` |

---

### 5.2 理论局限性与实证反例

#### 1. “容差机会约束”在非高斯感知误差下的失效
TRACE 的非对称融合依赖高斯误差假设（$z_\delta = 1.64$）。然而实证日志表明，系统最大的感知误差来源并非毫米级高斯深度噪声，而是 **SAM 3.1 误分割与遮挡导致的厚尾结构性错误**（`v2` 的 64 次抓取失败中，26 次直接源于模型指向了错误物体、背景或残缺碎片）。面对此类几十厘米的离散离群误差，给协方差加上几毫米的保守余量既无法防止碰撞，反而会收窄原本可行的狭窄通道。

#### 2. 末端空间优化与整臂校验脱节的结构性矛盾
TRACE 将轨迹优化严格限定在 6-DoF 末端 $SE(3)$ 空间，整臂碰撞与关节限位仅在后置 `certify` 中被动判定。当起止位姿靠近 Panda 的第 7 关节极限（$q_7 \in [2.3, 2.7]$ 对限位 $2.90\text{ rad}$）时，测地线旋转路径极易在整臂推演中被限位截断，直接返回 `no_path` 并消耗昂贵的 `REPAIR` 调用（`README.md:316` 明确记录该问题为主要剩余开销）。这暴露了“优化空间与约束空间错位”的固有代价。

#### 3. 手工几何精细化的“过拒悖论”（`unified` 反例）
从纯理论角度，`unified` 修正了 `v2` 的几乎所有几何缺陷（中空腔体、期望接触窗口、多方向滑入、抓前前瞻）。但实证结果却出现大幅倒退（`t03/t04/t09` 6/30 vs `v2` 10/30，平均耗时翻倍至 491 s）。其深层原因在于：**在存在 5 mm 体素离散化、视角盲区与分割抖动的真实感知栈上，串联多层严苛几何门槛会呈指数级放大假阴性率（False Rejection）**——例如 `t03 ep006` 中碗与抽屉前壁仅有 ~5 mm 物理间隙，5 mm 栅格直接将其判为叠墙而彻底拒入。

#### 4. 学习型接触策略的连续负例与“伪闭环”风险
- **三次低于基础律**：`lrl` M1 策略多项低于基础律、`lrl` M1E 陷入探索与入口可行性死锁、`ucs` G1 策略（42.1%）低于螺距柔顺基础律（49.2%），说明高维连续接触控制中，策略极易在奖励塑形偏差、分布偏移或过度施力下退化。
- **反例警示——抽屉通道消融**：`GCP` Step 1A 交付报告记录，关抽屉任务在遮蔽 $\Delta\tau$ 与在线深度后成功率依然是 **44/50（88.0%）**，与全输入完全持平。这一反例表明，至少在当前抽屉测试上，策略并不依赖在线深度与力矩反馈，极可能主要靠入口采样器与开环前推完成任务；若不加通道消融，极易将入口与柔顺律的功劳误归因于视觉-力矩闭环网络。

#### 5. 6-DoF 机械臂下关节力矩残差 $r_{\text{link}}$ 的数学不可辨识性
GCP 计划提出利用零空间残差 $r_{\text{link}} = \|r - J^\top \hat{w}_{\text{ext}}\|_2$ 检测“前臂/腕部连杆撞击上层抽屉”（这是 7-DoF 冗余臂在腕部 F/T 读数为零时的独特优势）。但从线性代数上看，对于目标部署硬件 **6-DoF PiPER-X**，在非奇异位姿下雅可比 $J \in \mathbb{R}^{6\times 6}$ 满秩可逆，此时无阻尼方程 $J^\top w = r$ 恒有精确解 $w = J^{-\top} r$，从而 **$r - J^\top w \equiv 0$**（仅在正则项 $\lambda^2 I_6$ 附近有微小泄余）。因此，**在 6-DoF 臂上，$r_{\text{link}}$ 在数学上无法独立区分上游连杆碰撞与末端接触外力**（`src/atrace/gcp.py:160` 代码注释本身亦指出了这一点）。此外，减速器静摩擦死区可能完全吞噬轻接触信号。

#### 6. 评估指标与分母陷阱
- **提前判胜伪影**：`v2` 65/100 受益于 LIBERO 在夹爪悬空未松手时即判定成功；而 GCP 启用了“释放-撤离-10 步稳定”严口径，跨版本直接对比原始分数会严重偏袒早期版本。
- **条件分母偏差**：`ucs` G0 报告的 96.7%（29/30）仅在采样器成功找到候选的子集上计算，全部分母实际为 29/60（48.3%）。所有未来评估必须按固定预抽分母 $N$ 同时报告入口覆盖率与无条件成功率。

---

### 5.3 替代解释

面对已观测到的性能提升或退化，存在以下不可忽略的竞争性解释：

1. **TRACE 的收益主要来自“契约与重定时”，而非“非凸退火搜索”**：`trace4` 中 79% 的认证轨迹由直线 Fast Path 直接解决，合成基准 S1–S6 上 10/12 种求解器组合全部满分饱和。一种合理的替代解释是：系统提速与降碰撞的主因在于**显式余量阶梯 + 耦合前馈跟踪 + 间隙感知重定时 + Standoff 解耦**，而多尺度 MPPI/L-BFGS 本身在多数桌面场景中的边际贡献尚未被充分隔离证明。
2. **接触阶段的收益主要来自“整行程入口采样 + 柔顺限幅”，而非“端到端神经网络策略”**：无论是 `ucs` 中基础柔顺律反超 RL 策略（49.2% vs 42.1%），还是 `GCP` Step 1A 抽屉遮蔽视觉与 $\Delta\tau$ 后保持 88%，都支持一个有力的竞争假说——在准静态刚体接触中，**运动学全行程可行入口 + 物理柔顺控制律**可能已经解决了 70%–85% 的难题，神经网络真正的不可替代价值需要限定在**强非直线轨迹（大角度铰链门）、主动滑脱重抓与窄腔精细插入**上单独证伪。
3. **检测器/策略的 Sim-to-Harness 落差源于分布错配而非容量不足**：`lrl` M1 检测器验证集精度达 97.6% 却在 Harness 实战中大规模误判，更可能是 StageSim 与真实 Harness 在初始姿态误差、物体刚度及控制器状态上存在隐性分布偏移，而非网络架构本身失效。

---

### 5.4 适用边界

| 维度 | 适用域（In-Scope） | 越界域（Out-of-Scope） |
|---|---|---|
| **物理动力学** | 准静态刚体操作：抓、放、浅/侧腔插入、1-DoF 抽屉/门/旋钮、刚体平面推动 | 动态抛掷、倾倒流体、连续擦拭、柔性体/织物变形、强手内滑动与灵巧手多指操作 |
| **感知条件** | 有标定 RGB-D、静态/慢变桌面环境、不透明漫反射刚体 | 透明/镜面/极细物体（深度空洞与无标签配准失效）、高频动态障碍物（证书持续作废） |
| **实时性约束** | 离线/任务级执行（当前单局端到端墙钟耗时约 175–490 s；TRACE Fast Path p95 约 0.69–0.80 s） | 强实时高节拍产线（VLM 等待、SAM3 分割与 CPU 回调构成主要延迟，尚未达到 Fast Path 0.5 s 目标） |
| **硬件依赖** | 已知精确运动学与碰撞几何模型的机械臂（当前仅在 7-DoF Panda 仿真验证） | 未标定运动学臂；6-DoF 无腕力真机（PiPER-X）目前处于架构兼容与待标定阶段 |

---

### 5.5 现实检验与可证伪实验路径

为严格检验上述理论假设与待证推测，应执行以下四类可直接证伪的现实检验：

1. **同起点配对因果消融（区分“入口/柔顺”与“闭环策略”）**：
   - 在完全相同的预抽固定分母 $N$（零跳过）上，对比四组同起点分支：`仅基础柔顺律`、`完整 GCP`、`GCP 遮蔽在线深度`、`GCP 遮蔽 Δτ`；
   - 同步运行**目标符号翻转 / 随机目标混洗对照**（要求成功率 $\le 2\%$），检验策略是否真正受目标条件因果驱动；
   - 同时报告四级漏斗指标：入口覆盖率、条件成功率、**无条件成功率（附 95% Wilson 区间）**、机器人+手持物 P95 穿透深度。

2. **TRACE 搜索与契约解耦消融（区分“搜索算法”与“工程契约”）**：
   - 对比 `--motion v0`（关闭退火搜索，仅保留 TRACE 契约、Fast Path、CP-5 种子、整臂认证与重定时）与 `--motion trace`，在批量真实任务上配合 `--true-scene` 与 `trace_measures.py` 测量证书诚实度（目标 $\ge 95\%$）与缺陷归因（感知误差 vs 跟踪误差），并构造高难非饱和合成基准以检验求解器差异。

3. **严格统一口径的未见机构与端到端盲测**：
   - 保持零 LIBERO 机构入训，待 Step 1B 完成后在 6 个未见 LIBERO 机构（`short_cabinet`, `short_fridge`, `slide_cabinet`, `window`, `faucet`, `basin_faucet`）及外部基准（如 RoboCasa）上做一次性冻结盲测；
   - 将 `GCP` 接入 `Harness` 后，以统一严口径（延迟退出、释放撤离后 10 步稳定、全碰撞扫描 $< 1\text{ mm}$、$\le 200\text{ s}$）在未审阅保留场景上与 `v2` / `ucs` 同口径对照。

4. **PiPER-X 真机前置物理证伪检验**：
   - 在训练真机权重前，先在真实 6-DoF PiPER-X 上跨工作空间多姿态（特别包含靠近 $J_5 \to 0$ 奇异区）加载已知推/拉力，直接测出电机电流残差 $\Delta\tau$ 的**有效力分辨死区（单位：N）与换向迟滞带宽**；
   - 若实测死区大于轻物体/低阻尼门推拉所需接触力阈值，则证明“零腕力传感仅靠 $\Delta\tau$”在该力段失效，必须调整硬件选型（加装指尖/腕部触力觉）或将触觉闭环任务收缩至视觉位移可观测区间。
