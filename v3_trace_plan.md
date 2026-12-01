# `v3_trace` 实现与评测计划

## 1. 目标与第一性原则

在 `/workspace/agentic_trace` 中新增 `--placement v3_trace`（完整保留 `v2`、`ucs`、`ucs_r1`、`portal` 等既有路径与评分器），用一套**零人为几何先验**的闭环架构同时覆盖敞口桌面放置与铰接机构操作（拉开门/屉、侧向/折线塞入有顶腔体、圆弧/直线推关门/屉、翻正侧躺物体）：

1. **决策与动作空间 100% 原生对齐 `v3_r1`**：直接向 Astra 提供双视角正立 RGB、精确相机内外参、夹爪固定几何与实测本体状态，接收 `1–24` 段世界系 6D 批次 `(xyz_m, quaternion_wxyz, profile: transit | contact)` + `open / close / wait` + `checkpoint` + 按需 `measure`。**不写任何顶抓优先、入口分类、直推假设或把手形状启发式。**
2. **用真实 RGB-D 替换单目深度预测**：`status="measure"` 直接读取校准后的真实 RGB-D 点云与 SAM 3.1 分割，毫米级返回细把手、门边、深抽屉底或微波炉内腔的真实三维点面数据。
3. **严格切分 `transit` 与 `contact` 职责边界**：
   - `profile="transit"` 交由 `TRACE` 在持续光线雕刻的 RGB-D 场景图上做**全臂 + 手持物无碰撞路径认证**；
   - `profile="contact"` **绝不调用 `TRACE`、绝不挂点云距离硬拦截锁**，完全按柔顺阻抗片段执行，支持多段连续航点拼出 L 型越障入屉或圆弧关门。

---

## 2. 模块划分与文件改动范围

整个实现控制在约 400 行以内，独立放在 `src/atrace/` 下的三个新模块中，仅在入口处做最小挂载：

| 文件 | 职责说明 |
| :--- | :--- |
| `src/atrace/v3_protocol.py`（新增） | 移植 [protocol.py](file:///workspace/astra_harness_v3_r1/src/gpt_field/foundation_vision_harness_V3/protocol.py) 与 [astranomy_agentic_geometry.py](file:///workspace/astra_harness_v3_r1/src/gpt_field/astranomy_agentic_geometry.py) 的 JSON Schema、契约校验、6 轮有界历史摘要与双视角标定元数据生成；微调 `INSTRUCTIONS` 中的两句话，如实告知模型：`transit` 由全臂/载荷体素规划器认证（无需手填粗略 `avoid_boxes` 充当碰撞保证），`measure` 基于实测校准 RGB-D + SAM。 |
| `src/atrace/v3_measure.py`（新增） | 实现对齐 [vision_tools.py](file:///workspace/astra_harness_v3_r1/src/gpt_field/foundation_vision_harness_V3/vision_tools.py) 输出字段的按需测量工具（`point`、`surface`、`segment`），直接使用 `SimRobot.capture()` 的真实深度与既有 `Sam3Segmenter`，返回 `point_world_m`、`visible_bounds_m`、`local_normal` 与双目交叉一致性。 |
| `src/atrace/v3_trace.py`（新增） | 主执行循环 `run_v3_trace(harness)`：维护持续光线雕刻 `SceneMap`、处理模型批次队列、桥接 `transit` 到 `TraceMotion`、执行 `contact` 柔顺片段与 `open/close`、自动挂载/卸载手持 3D 点云载荷，并在检查点或受阻中断时拼装反馈。 |
| [harness.py](file:///workspace/agentic_trace/src/atrace/harness.py) / [run_episode.py](file:///workspace/agentic_trace/scripts/run_episode.py)（轻改） | 在 `--placement` 选项中加入 `v3_trace` 并分发至 `run_v3_trace(self)`，复用全部现有录像、事件日志与碰撞评测器。 |

---

## 3. 四个决定成败的底层技术细节

```mermaid
flowchart LR
    A["双视角正立 RGB + 相机/夹爪标定 + 实测位姿"] --> B["Astra (v3_r1 原生 6D 契约)"]
    B -- "status = measure" --> M["v3_measure: 真实 RGB-D + SAM 3.1"]
    M -- "毫米级世界 3D 点 / 法向 / 包围盒" --> B
    B -- "status = execute (1..24 segments)" --> Q["批次执行队列"]
    Q -- "profile = transit (1..3 候选)" --> T["TRACE 全臂+载荷规划 (含 180° 对称 & 0-3cm 微退让)"]
    Q -- "profile = contact / open / close" --> C["柔顺 OSC 片段执行 (无体素锁, 停滞/指缝/力守卫)"]
    T --> F["checkpoint 或提前受阻时采新图回报"]
    C --> F
    F --> B
```

### 3.1 坐标系与手爪轴向精确桥接（防 $90^\circ$ 与正负号错位）
> [!IMPORTANT]
> `v3_r1` 与 `agentic_trace` 在手爪参考系和相机参考系上存在两处固定定义差异，必须在适配层精确转换，严禁混用：

1. **手爪姿态系（`right_hand` vs `grip_site`）**：
   - `v3_r1` 契约中，`xyz_m` 是 `gripper0_grip_site` 世界坐标，而 `quaternion_wxyz` 是 **`robot0_right_hand` 世界朝向**（`+Y` 为手指闭合轴，`+Z` 为进近轴，见 [astranomy_agentic_geometry.py](file:///workspace/astra_harness_v3_r1/src/gpt_field/astranomy_agentic_geometry.py#L35-L40)）。
   - `agentic_trace` 的 `SimRobot`、`RobotModel` 与 `TraceMotion` 统一使用 **`gripper0_grip_site` 世界朝向**（`+X` 为手指闭合轴，`+Z` 为进近轴，见 [robot_model.py](file:///workspace/agentic_trace/src/atrace/robot_model.py#L97-L100)）。
   - 适配层在初始化时直接从 `RobotModel` 读取固定旋转偏置 $R_{\text{hand}\to\text{site}}$：上报 `robot_pose_wxyz` 时转换回 `right_hand`（并保持四元数半球符号连续），下发给 `TRACE` 与 `SimRobot.step` 时统一右乘 $R_{\text{hand}\to\text{site}}$。
2. **相机标定系（OpenGL 整数像素中心 vs OpenCV 半像素中心）**：
   - 传给 Astra 的 `geometry` 严格遵循 `astranomy-agentic-panda-camera-v2` 规范（MuJoCo OpenGL 相机轴 `-Z` 前向、`+Y` 向上，主点 `(size-1)/2`，腕部相机外参由同一时刻关节角正运动学导出），并通过 `validate_geometry_metadata` 校验。
   - 内部点云反投影与 `SceneMap` 继续使用 `Frame` 自带的校准内参与深度图，两者围绕同一帧图像严格同步。

### 3.2 持续光线雕刻地图（无 2.5D 实心柱填充）
- 全程维护同一个 `SceneMap` 实例（不按最近 8 帧清空重置），每次观测和检查点调用 `scene.integrate(head)`、`scene.integrate(wrist)` 与 `carve_robot()`：
  - 被拉开的抽屉、推开的炉门，在新深度光线穿过原位置时自动被雕刻为 `FREE`（[perception.py](file:///workspace/agentic_trace/src/atrace/perception.py#L293)）；
  - **不调用 `insert_object` 的 2.5D 向下实心填充**，杜绝把微波炉顶板下方或上层抽屉下方的腔体误填成实心障碍。

### 3.3 `transit` 段与 `TRACE` 的弹性交接 + 自动载荷挂载
1. **跨桌面单跳包络放宽**：`v3_r1` 原版因无全身规划器将单段 `transit` 限制在 `0.50 m / 1.2 rad`；接入 `TRACE` 后放宽至 `1.0 m / 3.15 rad`，使跨桌面抓取与转运无需人为拆段；`contact` 段保持 `0.08 m / 0.5 rad` 的精细步幅约束。
2. **多候选与微退让缓冲（防止毫米级安全裕度误杀）**：
   - 将当前段 `1–3` 个候选位姿（空爪时自动加入绕进近轴 $180^\circ$ 对称解，并求解多组肘部零空间 IK）构建为 `EndCandidate` 集合，设置 `standoff=(0.0, 0.03)` 沿 `-approach` 轴允许最多 `3 cm` 自动退让。
   - 若首选抓前点或洞口准备点擦到 `TRACE` 的 2 cm 安全管边缘，`TRACE` 自动停在无碰撞退让点，剩余 `1–3 cm` 自然由后续段补齐，避免频繁触发 `no_path` 回调模型。
3. **手持物点云懒挂载（避免把固定把手误挂为载荷）**：
   - 仅当 `gripper_command == "close"`、实测指缝稳定 `> 2 mm` **且即将进入 `transit` 段**（即已完成抓取或抬离，而非正拉着抽屉把手走 `contact` 段）时，利用腕部/顶部 RGB-D（结合当前段 `object` 名称做 SAM 掩码或提取指垫间连通点云）构建 `Attached` 挂载至 `checker.attached`，并清理原驻留体素；执行 `open` 后立即解除挂载。

### 3.4 `contact` 柔顺控制与本体中断守卫
- **纯柔顺直线跟踪**：每控制步将位置超前量限制在 `5 mm`、旋转超前量限制在 `0.1 rad`，保持当前夹爪开闭状态；允许多个 `contact` 段在队列内无缝衔接（支持 L 型入屉、多段圆弧关门、接触中调整姿态）。
- **无点云硬锁，仅用实测物理事件中断队列**：
  - 运动停滞（连续 12 步进展 `< 0.8 mm`，如触底、顶到门锁或受阻）；
  - 持物期间指缝异常张大或闭合归零（滑落 / 脱手）；
  - 腕部外力突变超过安全上限（`25 N`，防止硬顶损坏）；
  - 到达模型显式标记的 `checkpoint`（`observe | held | released`）。
- 一旦触发提前中断，立即清空当前批次剩余未执行段，拍摄最新双视角图像，连同停止原因、实测 `robot_pose_wxyz`、实测指缝（mm）与已完成段摘要一并回传给 Astra 决策下一步。

---

## 4. 实施与实测验证步骤

遵循“少写静态空转检查、直接上仿真闭环用真实任务检验”的原则，分三步推进：

1. **实现核心三模块并打通单局运行**
   - 完成 `v3_protocol.py`、`v3_measure.py`、`v3_trace.py` 及 `run_episode.py` 的 `--placement v3_trace` 接入。
   - 跑通 1 局快速冒烟测试，核对 `events.jsonl` 中的相机外参校验、手爪四元数往返一致性、`measure` 返回坐标与 `TRACE` 请求日志。
2. **Stock LIBERO 四类典型场景实跑调优（仅用 Stock 初始状态 0）**
   - 覆盖全部关键物理形态：
     - `libero_goal / put_the_bowl_on_the_plate`（敞口桌面抓取放置效率与准确性）
     - `libero_90 / KITCHEN_SCENE7_open_the_microwave`（1 cm 竖杆把手精定位与圆弧拉门）
     - `libero_90 / KITCHEN_SCENE1_open_the_bottom_drawer_of_the_cabinet`（近地横杆把手抓取与滑轨拉抽屉）
     - `libero_goal / open_the_top_drawer_and_put_the_bowl_inside`（拉开抽屉 + 放入碗组合长程任务）
   - 根据真实录像与 `events.jsonl` 修正暴露出的接口摩擦点（如载荷点云截取边界、`TRACE` 退让衔接等）。
3. **冻结版本，跑 25 局 `Libero10-Collision` 同条件盲测**
   - 冻结代码快照，在相同初始状态、相同 `gpt-6.2-astra` `high`、相同 `600 s / 50 calls` 上限与指令下完整运行 `t03`（10 局）、`t09`（10 局）、`t04`（5 局）共 25 局，保存全部录像与碰撞明细，与 `v2`（9/25）、`ucs_r1`（4/25）、`portal`（1/25）做逐项同表对比。
