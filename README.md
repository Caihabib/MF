# MF | 多模态融合目标检测

![MF 融合结果界面](docs/ui-preview.png)

面向视觉与热成像检测结果的多模态目标检测融合算法研究原型。系统读取两个模态检测器输出的边界框、类别与置信度，完成来源加权融合、重复框合并、类别冲突消解和检测指标评估。

> 本项目是依据原始科研训练主题制作的可运行算法原型与作品说明。实验室原始训练代码、模型权重和实验数据未公开，因此不冒充原始实验系统。

- 项目周期：2025.03 - 2025.06
- 个人职责：负责人
- 项目成果：校级优秀科研训练项目

## 实现功能

- 解析视觉和热成像检测器 JSON 输出。
- 按类别执行来源加权 Weighted Box Fusion。
- 根据 IoU 阈值合并跨模态重复检测。
- 支持类别级 precision、recall、F1、AP 和整体 mAP 评估。
- 在 Web 页面中可视化融合框、来源和置信度。
- 提供 REST API 与命令行工具，可替换为真实检测器输出。
- 内置可视化与热成像示例检测结果，可直接运行验证。

## 方法

1. 对两个模态的检测框按类别分组。
2. 使用视觉权重和热成像权重缩放每个检测分数。
3. 按加权分数排序，并通过 IoU 阈值进行贪心聚类。
4. 对同一簇内的框执行分数加权坐标平均。
5. 若同一目标来自多个模态，加入多源一致性奖励。
6. 过滤低于阈值的融合结果。
7. 若提供标注，按类别执行贪心匹配并计算 precision、recall、F1 与 AP。

## 运行

安装依赖：

```powershell
python -m pip install -r requirements.txt
```

启动 Web 应用：

```powershell
python app.py
```

打开：

```text
http://127.0.0.1:8020
```

完整示例可直接使用：

```powershell
python -m mf.cli
```

命令行结果写入：

```text
outputs/fusion_result.json
```

## JSON 格式

```json
{
  "detections": [
    {
      "bbox": [42, 62, 264, 458],
      "score": 0.91,
      "class_id": "person"
    }
  ]
}
```

输入文件：

- `examples/visual_detections.json`
- `examples/thermal_detections.json`
- `examples/ground_truth.json`

真实使用时，将视觉模型和热成像模型的输出转换为上述格式即可接入融合模块。

## 接口

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| GET | `/health` | 服务状态 |
| POST | `/api/fuse` | 执行多模态检测融合 |
| GET | `/examples/{filename}` | 获取示例检测文件 |
| GET | `/docs` | FastAPI 接口文档 |

请求参数还支持：

- `iou_threshold`：框匹配 IoU 阈值
- `visual_weight`：视觉模态权重
- `thermal_weight`：热成像模态权重
- `score_threshold`：输出分数阈值

## 目录

```text
app.py                    FastAPI + Web 服务
index.html                交互式融合界面
mf/fusion.py              框融合与评估核心算法
mf/cli.py                 命令行工具
examples/                 示例检测结果与标注
tests/test_fusion.py      算法测试
run.bat                   启动 Web 应用
run_cli.bat               运行命令行示例
requirements.txt          依赖清单
```

## 测试

```powershell
python -m unittest discover -s tests -v
```

## 适用边界

- 当前实现面向检测结果级融合，不包含视觉或热成像检测器本身的训练。
- 融合性能依赖输入检测器的类别体系和分数校准。
- 示例数据用于验证算法流程与接口，不代表原项目实验指标。
- 真实部署应增加时间同步、空间配准、类别映射和跨模态标定。
