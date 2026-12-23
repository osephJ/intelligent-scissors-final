# 基于智能剪刀的交互式图像轮廓提取

媒体计算课程大作业，选题 15，单人项目。依据 Mortensen 与 Barrett 的论文 *Intelligent Scissors for Image Composition*（SIGGRAPH 1995）。

[论文全文](https://www.cs.cornell.edu/courses/cs4670/2012fa/readings/mort-sigg95.pdf)

计划使用 Python、NumPy、Pillow 与 Python 自带的 Tkinter。自行实现三种边缘代价、八邻域 Dijkstra 搜索、路径回溯和路径冷却。

## 环境

推荐 Python 3.10–3.13，安装依赖：

```shell
python -m pip install -r requirements.txt
```

## 开发阶段

从初始化开始，按边缘代价、最短路径、交互、路径冷却、结果管理和实验的顺序实现和验证。AI 使用与验证记录见 [AI_LOG.md](AI_LOG.md)。
