# Local CT & X-ray 3D Viewer · 本地 CT 三维重建与 X 光投影对照

**English** · [简体中文](README.md#中文使用说明) · [Español](docs/intro/es.md) · [日本語](docs/intro/ja.md) · [Français](docs/intro/fr.md)

**[Agent Skill](SKILL.md) · [Held-out view demo](examples/holdout.html) · [Knee demo](examples/knee.html) · [Dental demo](examples/teeth.html) · [MIT](LICENSE)**

Explore DICOM or NIfTI CT volumes, segmentation masks and corresponding slices locally. Compare knee and dental X-ray projections using synthetic examples. All three demos run offline after download. In the held-out view demo, rotate two voxel models together or switch between front, side and top. Front and side determine one reconstruction for four synthetic objects. The independent top view reveals a missing corner but misses an internal cavity. Use the layer slider to inspect the difference. For visualization and record keeping only. No diagnosis or surgical measurements.

To install, copy the complete `personal-imaging-3d` folder (rename it from `personal-imaging-3d-main` if you downloaded the ZIP) into your agent's skills directory. For feedback, [open an issue using only the synthetic examples](https://github.com/TomFairMind/personal-imaging-3d/issues/new). Never attach personal images, reports, identifiers or private logs.

## 中文使用说明

仅供本地可视化和资料整理，不用于诊断或手术测量。请勿上传患者资料。用 CT 生成可旋转、平移、缩放的分层三维模型。选中一个结构就能回看对应的示例切片，开关分割轮廓，核对来源。无需网页服务器。

[使用说明](SKILL.md) · [逐器官复核](references/organ-review.md) · [个人健康时间线](references/health-timeline.md) · [合成测试代码](scripts/selftest.py)

## 离线体验三套演示

[下载仓库 ZIP](https://github.com/TomFairMind/personal-imaging-3d/archive/refs/heads/main.zip) 并解压，在浏览器中打开下列 HTML 文件。演示均使用虚构数据，无需安装 Python 或启动服务器。膝部和牙片演示需要 WebGL 2。

| 演示文件 | 可以试什么 |
|---|---|
| [examples/holdout.html](examples/holdout.html) | 选「封闭空腔」→「俯视」→「逐层剖面」，看三幅投影都重合时，内部为什么仍多填了 24 个体素 |
| [examples/knee.html](examples/knee.html) | 拖动「参考 → 拟合」，切换四种投影，比较八组同片比例与拟合前后的轮廓 |
| [examples/teeth.html](examples/teeth.html) | 切到侧面调节假设厚度，再回原片方向，观察同一轮廓怎样对应不同的三维形状 |

详见[投影拟合、留出验证和输入格式](references/projection-fit.md)。单凭普通 X 光的投影吻合，无法确定唯一的三维形状。

## 选择输入和方法

| 手头的资料 | 可以得到什么 |
|---|---|
| 常规 CT DICOM 序列 | 保留物理方向和层位对应关系的体积，以及多窗预览 |
| CT 与同一网格的结构掩膜 | 按现有分割显示骨骼、内脏、肌肉和血管，导出离线 HTML、分层 GLB 和位置索引 |
| DX / CR 原片 | 在同一网页独立查看二维投影，不自动对准 CT |
| 膝部多体位片上的人工跨度 | 按同片比例调整参考骨形，列出未吻合的比例 |
| 牙片与手描可见边界 | 回投轮廓，用滑杆比较不同厚度假设，按片分别显示 |
| 经过几何校正的正交二值轮廓 | 正面和侧面确定体素外包络。可留出俯视剪影，单独统计重建多出和缺少的像素 |
| 正式影像报告 | 对照检查范围、原文、已看的切面、局限与待核实问题 |

## 运行合成演示

用 Python 3.11+ 在独立环境中从仓库根目录运行。下列命令适用于 macOS 或 Linux，只生成虚构几何体和模拟影像。首次安装依赖需要联网。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
DEMO="$(mktemp -d)"
python -B scripts/selftest.py --out "$DEMO/example"
python -B scripts/projection_fit.py demo --out "$DEMO/fit"
python -B scripts/test_projection_fit.py
python -B scripts/holdout.py --truth
echo "$DEMO/example/view.html"
```

用支持 WebGL 2 的浏览器打开输出的 `view.html`。选「肝」→「单独看」→「核对切片」→「显示轮廓」。打开 `slices/review.html` 可用方向键逐层浏览第 7 至 19 层。其他三维软件可导入 `preview.glb`。演示使用已知几何掩膜，不需要模型权重。

## 作为 Skill 使用

将仓库根目录放在支持 Agent Skills 的客户端技能目录下，文件夹名保留 `personal-imaging-3d`。重新加载后，试着输入「用 $personal-imaging-3d 在本机跑全合成演示，核对左右方向和切片层号」。先确认本地 Python 环境，避免把独立环境或数据放入待提交文件。

真实 CT 需要已有结构掩膜或另备获准的本地模型。详见[分割步骤和限制](SKILL.md)。仓库不附任何患者资料、生成模型、权重或第三方数据集。影像与衍生文件保存在仓库外的私有目录，即使仓库设为私有也不要上传。

**演示中的「肝」「肺」等均为虚构几何体，与任何个人影像无关。** 本工具只用于资料整理、定位和可视化。CT 分割、示例切片、X 光投影和模拟外形均不能用于确诊、排除疾病、计算手术尺寸或替代放射科阅片。

## 开源许可

本项目的原创代码和文档采用 [MIT 许可](LICENSE)。复制或分发全部或实质性部分时，请保留版权声明和许可文本。第三方依赖、模型、权重及数据集适用各自的许可。
