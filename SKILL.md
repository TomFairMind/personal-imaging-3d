---
name: personal-imaging-3d
description: Visualize local CT scans and segmentation masks in 3D from DICOM or NIfTI. Compare slices and X-ray projections for the knee or teeth. Test a two-view visual hull against a held-out top silhouette. Also supports organizing a local health timeline. 适用于本机 CT 分层重建、逐器官对照、膝部和牙片投影拟合、留出视角验证、历次复查及就诊、处方、化验和测量时间线整理。仅限资料整理与可视化，不用于诊断。
---

# Local CT & X-ray 3D Viewer · 本地影像三维可视化

要检验投影吻合与三维形状的区别，打开[合成方块对照](examples/holdout.html)，选「封闭空腔」→「俯视」→「逐层剖面」。用 `python -B scripts/holdout.py --truth` 复算四个模拟原物。分开报告投影像素差与模拟原物的体素差。只有剪影时不能推算内部体素误差。演示无需个人资料。

只做膝片或牙片建模时直接进入[投影拟合方法](references/projection-fit.md)，跳过 CT 和分割步骤。离线演示见 [膝部](examples/knee.html) 与 [牙片](examples/teeth.html)。严格区分 CT 分割、投影约束和纯假设。个体输入及衍生结果只保存在授权的本机私有目录。

整理就诊、处方、症状、化验、测量和检查记录时，按[个人健康时间线](references/health-timeline.md)核对归属、采集日期、来源、版本和可比性。仅做记录时跳过影像流程。

按目标选择操作。只解释报告时不做分割。只建模时不推断病情。要核对内脏、比较历次检查或写入个人档案，先读[器官复核与记录模板](references/organ-review.md)。涉及急性危险症状先处理安全问题，勿等待建模。

## 开始前

- 仅用授权的本机资料。以至少两项独立身份信息人工核对每组影像和报告，再核实检查号、日期、部位、侧别、体位、增强期相、范围和完整性。代码仅校验部分字段一致，不能代替本人核对。跨检查、跨来源、掩膜与 CT 必须分别确认。归属不明就分开。
- 在非同步、非版本库的本地私有目录保存输入与输出。运行前核实路径。原件只读，所有输出目录都用新名字。脚本不检测所有同步位置。真实影像、报告、权重、模型、网页、截图、索引、路径和运行日志一律留在本机。禁止随代码上传、推送、建立公网服务或传给在线模型。未授权本地看图时只整理允许的文字。
- DICOM 可能含烧录身份文字，删除头信息也可能留下识别信息。网页内嵌切片、完整投影预览与网格。模型也可能识别个人。参见 [DICOM 像素清理规范](https://dicom.nema.org/medical/dicom/2024e/output/chtml/part15/sect_E.3.2.html)。不要执行取片包里的程序。
- 预先在受信任的独立 Python 3.11+ 环境准备依赖。仅用合成数据联网准备工具，实际资料处理时离线。以下命令从本 Skill 根目录运行，`CASE` 指向用户选定的私有目录。仅在输入与授权明确后执行对应步骤。

```sh
python -m pip install -r requirements.txt
: "${CASE:?请先设置 CASE 为已确认的本机私有目录}"
python -B scripts/selftest.py --out "$CASE/demo"
```

打开 `demo/view.html` 检验本地 WebGL 2、方向、透明度及二维切面。合成几何体验证软件链路，不能验证临床准确性。

## 1　选择原件并重建体积

```sh
python -B scripts/anatomy.py convert --dicom "$CASE/series" --out "$CASE/volume"
```

单个目录仅含同一次常规原始单帧 CT 序列。预先排除定位片、派生图、多能量、多期混合、倾斜机架、多帧及不支持的压缩编码。不要按文件名或实例号排序。按[影像平面规范](https://dicom.nema.org/medical/dicom/2026c/output/chtml/part03/sect_C.7.6.2.html)将切片位置投影至法向量，使用行列间距和实测层中心距，按[CT 模块](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.2.html)逐层转换为 HU。均匀漏层或缺首尾可通过几何检查，另核预期张数、范围与层距。遇不支持的序列就停在可核的原件，不补假层。

`volume/ct.nii.gz` 按列、行、层存储，仿射矩阵给出 RAS 毫米坐标。`volume/source_map.json` 含原文件路径、UID、实例号及 LPS 位置。界面的层号 `k` 从 1 起，对应索引 `slices[k-1]`。外部 NIfTI 必须独立核实是以 HU 表达的 CT、方向正确且单位为毫米。没有对应表就只报网格层号。

## 2　取得可追溯的结构掩膜

优先用已人工核实的同序列二值 NIfTI 分割，每个结构一份文件，必须同尺寸、同仿射，取值限 0 和 1。文件名仅用解剖类别，如 `liver.nii.gz`、`rib_right_1.nii.gz`。核对来源和左右，网格相同也可能来自另一人。无分割时任选一种本地方法。

- **上游工具**　参照 [TotalSegmentator 官方文档](https://github.com/wasserth/TotalSegmentator)在独立环境按许可预装工具和权重。上游默认发送使用统计，先按文档将 `$HOME/.totalsegmentator/config.json` 的 `send_usage_stats` 设为 `false`，准备完成后断网再接入实际影像。以默认 `total` 输出逐结构掩膜，保留工具版本与参数。外部分割失败时不自动切换在线服务。
- **可选本地适配器**　仅限已获许可、来源可信的特定 3 mm 版本。另需 PyTorch 与 dynamic-network-architectures，测试环境为 torch 2.15.0 和 dynamic-network-architectures 0.4.4。`WEIGHTS` 指向含 plans.json、dataset.json 和 fold_0 的目录。按三份文件指纹匹配，版本不符时改用外部分割。适配器采用 3 mm RAS 网格、线性插值、重叠分块推理及最近邻标签回投，与上游流程不同。小结构、边缘和标签都可能出错。仅输出非空的结构掩膜，排除囊肿类别。禁止作为病灶检测器。

```sh
# 方法一，使用已备好的上游环境
TotalSegmentator -i "$CASE/volume/ct.nii.gz" -o "$CASE/masks"

# 或方法二，使用匹配的本地权重
python -B scripts/segment_local.py --ct "$CASE/volume/ct.nii.gz" --weights "$WEIGHTS" --out "$CASE/masks"
```

## 3　打开分层模型

```sh
python -B scripts/anatomy.py build --ct "$CASE/volume/ct.nii.gz" --masks "$CASE/masks" --out "$CASE/model"
```

- `model/view.html` 双击本地打开。按受检者本人的前后左右观察。拖动旋转，滚轮缩放，选择「平移」再拖动，触屏可双指缩放平移。选结构名后可单独看、隐藏或调不透明度。半透明叠加是近似显示，不能证明接触或压迫。选「核对切片」先看无遮挡预览，再开关黄色轮廓。前视时受检者右侧在屏幕左方。
- `model/preview.glb` 是分层表面网格，单位米，坐标依次为右、上、后。其他软件默认可能从背面打开。`model/index.json` 记录掩膜覆盖层、示例层、触边、窗和复核状态。自动封口可能造成完整假象，圆形视野截断也可能不触及矩形边界。逐器官回原片确认。仅看到模型不能说明神经走向或判断异常。
- 缺掩膜可用 `--dense 300` 替换 `--masks` 及其参数，仅预览高密度区域，会包含造影剂、金属等，也可能漏骨。不要称为完整骨骼。大检查可按结构分批并调低 `--faces`，最多 180 个掩膜。精简网格仅供浏览。

## 4　X 光和切面复核

- 膝片的四个视图可通过同片跨度比值约束示意网格。牙片可逐张描出可见轮廓，生成多种厚度并把三维表面投回本片核对。使用 [projection_fit.py](scripts/projection_fit.py) 和[输入说明](references/projection-fit.md)。实际看过哪些片、用了哪些轮廓、哪些方向是估计、哪些位置未吻合，都要分开交代。禁止把投影吻合度当作诊断或三维精度。

- 如需把投影放在同一网页，逐张确认归属和烧录文字风险后给 `build` 加 `--xray "$CASE/front.dcm"`，最多重复 8 次。仅支持单帧 DX/CR 的简化灰度预览。按存储方向显示，未应用完整显示协议，未做配准，核对侧标和投照方向必须回原件。单幅投影缺少深度。只有 PNG、普通正侧位片或未知几何时保留二维参考，不能还原内部结构。
- 仅当已独立校正为同姿势、等距正交投影、同一尺度、同一行对应同一高度的白色实心二值剪影时，才可用 `hull` 单独模拟外包络。两图顶部均为头侧，从屏幕左至右正面为本人右至左，侧面为后至前。`--rectified` 仅表示操作者已核实，脚本不做校正。输出无物理尺度，不能测量或混入真实 CT。投影中重叠、遮挡或内部空洞不能靠轮廓恢复。
- 如有独立校正的俯视剪影，先留出，按[三视图方向及评分说明](references/projection-fit.md)给 `hull` 加 `--holdout-top`。从 `holdout.json` 分列参与拟合与独立核对的像素差异。若已用第三张图选形、调参、配准到重建结果，或只有模型自身的回投，不能声称做过独立验证。没有合格第三视角就注明未验证。
- `slices` 用于逐批查看相邻原网格层，每批最多 100 张，范围两端都包含。可选 `soft`、`lung` 或 `bone`。需要轮廓时可加 `--mask "$CASE/masks/liver.nii.gz"` 指定已核对来源的同网格掩膜。打开该批的 `review.html`，用方向键或滑条逐层核对。不要移走旁边的 PNG。斜切面不猜方位，回原始 DICOM 核对。在合格阅片软件核实细节，网页仅做预览。三维页的示例层取掩膜面积最大处，可能完全错过关注位置。

```sh
python -B scripts/anatomy.py hull --front "$CASE/front.png" --side "$CASE/side.png" --rectified --out "$CASE/simulation"
python -B scripts/anatomy.py slices --ct "$CASE/volume/ct.nii.gz" --window soft --range 1 8 --out "$CASE/soft-1"
```

## 5　交付

分列正式报告、实际看过的范围、可回查的辅助观察、缺口与下一步需医生确认的问题。给出本机模型、原片和记录入口。没有真实查看、没有外部工具执行或只有模拟结果时明确说明。按[模板](references/organ-review.md)保留时间线、版本和医生的原话。只在明确获准时更新本人的私有档案，并回读变动。
