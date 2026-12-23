# 基于智能剪刀的交互式图像轮廓提取

媒体计算课程大作业，选题 15，单人项目。依据 Mortensen 与 Barrett 的论文 *Intelligent Scissors for Image Composition*（SIGGRAPH 1995）。

[论文全文](https://www.cs.cornell.edu/courses/cs4670/2012fa/readings/mort-sigg95.pdf)

计划使用 Python、NumPy、Pillow 与 Python 自带的 Tkinter。自行实现三种边缘代价、八邻域 Dijkstra 搜索、路径回溯和路径冷却。

## 环境

推荐 Python 3.10–3.13，安装依赖：

```shell
python -m pip install -r requirements.txt
```

## 启动交互程序

```shell
python app.py
```

打开图像后，沿目标边缘设置锚点，移动鼠标查看实时路径，左键确认片段。右键或 Ctrl+Z 撤销，点“闭合轮廓”生成选区。右侧可改变三个特征的权重，或切换默认组合和仅梯度幅值。

开启“路径冷却”时，程序根据公共路径前缀保持的时间及经过的不同光标位置数自动固定片段。白点是人工锚点，橙点是自动锚点，二者均可撤销。默认时间 300 ms、不同光标数 3、最小片段 16 个路径步，光标端始终保留 8 个未固定路径步。

点击“保存项目”选择 `xxx.json` 文件位置，程序同时生成 `xxx_original.png`、`xxx_overlay.png`，已闭合时还生成 `xxx_mask.png`（0/255 二值图）。项目 JSON 保存当前权重、各片段的实际权重与坐标、人工及自动锚点、闭合状态和冷却参数。“打开项目”选择原 JSON 即可恢复状态，相关 PNG 应放在同一目录。建议为不同结果使用不同文件名。


## 开发阶段

从初始化开始，按边缘代价、最短路径、交互、路径冷却、结果管理和实验的顺序实现和验证。AI 使用与验证记录见 [AI_LOG.md](AI_LOG.md)。
