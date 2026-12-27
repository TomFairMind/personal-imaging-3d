# 个人影像三维重建与器官核对

一个在本机使用的中文 Agent Skill。用 CT 生成可旋转、平移、缩放的分层三维模型。选中一个结构就能回看对应的示例切片，开关分割轮廓，核对来源。无需网页服务器。

[使用说明](SKILL.md) · [逐器官复核](references/organ-review.md) · [个人健康时间线](references/health-timeline.md) · [合成测试代码](scripts/selftest.py)

| 手头的资料 | 可以得到什么 |
|---|---|
| 常规 CT DICOM 序列 | 保留物理方向和层位对应关系的体积，以及多窗预览 |
| CT 与同一网格的结构掩膜 | 按现有分割显示骨骼、内脏、肌肉和血管，导出离线 HTML、分层 GLB 和位置索引 |
| DX / CR 原片 | 在同一网页独立查看二维投影，不自动对准 CT |
| 经过几何校正的正交二值轮廓 | 独立的模拟外包络，无物理尺度，不恢复内部结构 |
| 正式影像报告 | 对照检查范围、原文、已看的切面、局限与待核实问题 |

## 运行合成演示

用 Python 3.11+ 在独立环境中从仓库根目录运行。下列命令适用于 macOS 或 Linux，只生成虚构几何体和模拟影像。首次安装依赖需要联网。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
DEMO="$(mktemp -d)"
python -B scripts/selftest.py --out "$DEMO/example"
echo "$DEMO/example/view.html"
```

用支持 WebGL 2 的浏览器打开输出的 `view.html`。选「肝」→「单独看」→「核对切片」→「显示轮廓」。打开 `slices/review.html` 可用方向键逐层浏览第 7 至 19 层。其他三维软件可导入 `preview.glb`。演示使用已知几何掩膜，不需要模型权重。

## 作为 Skill 使用

将仓库根目录放在支持 Agent Skills 的客户端技能目录下，文件夹名保留 `personal-imaging-3d`。重新加载后，试着输入「用 $personal-imaging-3d 在本机跑全合成演示，核对左右方向和切片层号」。先确认本地 Python 环境，避免把独立环境或数据放入待提交文件。

真实 CT 需要已有结构掩膜或另备获准的本地模型。详见[分割步骤和限制](SKILL.md)。仓库不附任何患者资料、生成模型、权重或第三方数据集。影像与衍生文件保存在仓库外的私有目录，即使仓库设为私有也不要上传。

**演示中的「肝」「肺」等均为虚构几何体，与任何个人影像无关。** 本工具只用于资料整理、定位和可视化。CT 分割、示例切片、X 光投影和模拟外形均不能用于确诊、排除疾病、计算手术尺寸或替代放射科阅片。
