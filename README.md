# 基于智能剪刀的交互式图像轮廓提取

媒体计算课程大作业，选题 15，单人项目。依据 Mortensen 与 Barrett 的论文 *Intelligent Scissors for Image Composition*（SIGGRAPH 1995）。

[论文全文](https://www.cs.cornell.edu/courses/cs4670/2012fa/readings/mort-sigg95.pdf)

使用 Python、NumPy、Pillow 与 Python 自带的 Tkinter。自行实现三种边缘代价、八邻域 Dijkstra 搜索、路径回溯和路径冷却。

## 环境

推荐 Python 3.10–3.13（实测 Windows 11、Python 3.13.3、NumPy 2.5.2、Pillow 12.3.0、Tk 8.6）。安装依赖：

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


## 复现实验

```shell
python experiments.py --samples-only
python experiments.py --verify-replay
```

第一条命令仅生成演示输入图像，可从界面打开 `results/clear/input.png`、`results/weak/input.png` 或 `results/texture/input.png`。也可直接打开真实书架照片 `data/bookshelf.jpg`。第二条命令运行完整实验并逐段重算确认路径（需要一定时间），将原图、参照掩码、项目 JSON、叠加图、二值蒙版与统计表写入 `results/`。省略 `--verify-replay` 可更快生成相同轮廓。`--output 路径` 可指定其他目录。

- `cost_comparison.csv`：三类 256×192 可控合成图和一幅 324×216 照片，每图使用相同八个手动锚点，对比仅梯度幅值与组合代价。合成图随机种子为 15，掩码 IoU 为交集像素数除以并集像素数，真实照片未标注参考掩码。
- `cooling_comparison.csv`：清晰和弱边界图，沿同一轮廓用 4° 的角度间隔模拟鼠标，每 100 ms 一次。距最近确认位置 12 个光标样本时手动确认，自动确认后按最接近的已经过光标位置重计。比较关闭、默认、快速、慢速冷却的锚点数、IoU 与耗时。
- `cooling_deviation.csv`：弱边界图上，规定光标在一段较强外侧边缘附近移动后返回目标边界。比较冷却参数导致的外部错误自动锚点（超出参考掩码 3 像素邻域）数量及最终 IoU。

计时采用 `time.perf_counter()`，`tree_mean_ms` 和 `tree_total_ms` 为实际完整路径树搜索的平均和合计时间，`preview_mean_ms` 是缓存树实际回溯的平均耗时（不含界面绘制）。模拟轨迹的 100 ms 是稳定性判定的虚拟时间，`compute_seconds` 才是程序实际计算时间。真实人工操作时间未测量。

## 算法和文件

| 文件 | 作用 |
|---|---|
| `livewire.py` | 三特征代价、图构造、Dijkstra、前驱回溯、路径冷却、轮廓状态及项目保存/载入 |
| `app.py` | Tkinter 交互界面，原图与预览显示 |
| `experiments.py` | 合成输入、固定锚点与脚本鼠标实验、结果导出 |

采用居中一阶差分、4 邻域离散拉普拉斯以及八邻域有向连接。零交叉由拉普拉斯异号相邻采样中绝对值较小者标记（相等时取正值者），精确零需分隔异号。梯度方向用单位切向与单位连接向量的夹角。梯度幅值代价对水平和垂直连接乘 1/√2、对斜向连接乘 1。默认权重 Z/D/G = 0.43/0.43/0.14，会归一化非负输入权重。Dijkstra 采用最小堆，N 个像素的八邻域图时间复杂度 O(N log N)，树空间 O(N)，路径预览为 O(L)（L 为路径长度）。算法始终在原图像素网格搜索。大图每次确定锚点需要构树时间，推荐课堂演示使用仓库中的小图。

## 数据和参考来源

- 论文：Eric N. Mortensen, William A. Barrett. *Intelligent Scissors for Image Composition*. SIGGRAPH 1995, pp. 191–198. [论文 PDF](https://www.cs.cornell.edu/courses/cs4670/2012fa/readings/mort-sigg95.pdf)。
- 三组合成图和参照掩码均由 `experiments.py` 生成，可复现，无外部图像许可限制。
- `data/bookshelf.jpg` 来自课程压缩包的 `data/exposure_fusion/sequence_01_bookshelf/03_middle.jpg`，缩放至 324×216 后保存。Kanita Karaduzovic-Hadziabdic, Jasminka Hasic Telalovic, and Rafał K. Mantiuk, *Multi-exposure image stacks for testing HDR deghosting methods*, 2017. DOI [10.17863/CAM.6881](https://doi.org/10.17863/CAM.6881)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- NumPy（数组与向量计算）、Pillow（图像读写、显示及多边形填充）和 Python 标准库（Tkinter、heapq）。

## 开发阶段

从初始化开始，按边缘代价、最短路径、交互、路径冷却、结果管理和实验的顺序实际提交 Git。AI 使用、实际修正与验证记录见 [AI_LOG.md](AI_LOG.md)。
