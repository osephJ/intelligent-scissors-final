"""Small Tkinter desktop demo for the Intelligent Scissors project."""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

from livewire import DEFAULT_WEIGHTS, PathCooling, Selection, load_project, save_project


class App:
    def __init__(self, root):
        self.root = root
        root.title("智能剪刀 · Live-Wire")
        root.geometry("1080x740")
        root.minsize(850, 720)
        self.selection = None
        self.preview = []
        self.cursor_point = None
        self.photo = None
        self.geometry = None
        self.cooling = PathCooling()

        top = ttk.Frame(root, padding=(12, 9))
        top.pack(fill="x")
        ttk.Label(top, text="智能剪刀", font=("Microsoft YaHei UI", 17, "bold")).pack(side="left", padx=(0, 20))
        for label, command in [("打开图片", self.open_image), ("打开项目", self.open_project),
                               ("保存项目", self.save_project), ("撤销", self.undo),
                               ("重置", self.reset), ("闭合轮廓", self.close_contour)]:
            ttk.Button(top, text=label, command=command).pack(side="left", padx=3)

        content = ttk.Frame(root, padding=(12, 0, 12, 6))
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=1)
        content.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(content, background="#25313d", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda event: self.draw_image())
        self.canvas.bind("<Motion>", self.mouse_move)
        self.canvas.bind("<Button-1>", self.mouse_click)
        self.canvas.bind("<Button-3>", lambda event: self.undo())
        self.canvas.bind("<Leave>", self.clear_preview)
        root.bind("<Control-z>", lambda event: self.undo())

        panel = ttk.Frame(content, padding=(15, 4, 0, 4), width=218)
        panel.grid(row=0, column=1, sticky="ns")
        ttk.Label(panel, text="边缘代价", font=("Microsoft YaHei UI", 12, "bold")).pack(anchor="w", pady=(0, 9))
        self.weight_vars = []
        for name, value in zip(("零交叉 Z", "梯度方向 D", "梯度幅值 G"), DEFAULT_WEIGHTS):
            row = ttk.Frame(panel)
            row.pack(fill="x", pady=3)
            ttk.Label(row, text=name).pack(side="left")
            variable = tk.StringVar(value=str(value))
            ttk.Entry(row, textvariable=variable, width=7).pack(side="right")
            self.weight_vars.append(variable)
        ttk.Button(panel, text="应用权重", command=self.apply_weights).pack(fill="x", pady=(8, 4))
        ttk.Button(panel, text="默认组合", command=lambda: self.preset(DEFAULT_WEIGHTS)).pack(fill="x", pady=2)
        ttk.Button(panel, text="仅梯度幅值", command=lambda: self.preset((0, 0, 1))).pack(fill="x", pady=2)

        ttk.Separator(panel).pack(fill="x", pady=10)
        self.cooling_enabled = tk.BooleanVar(value=False)
        ttk.Checkbutton(panel, text="启用路径冷却", variable=self.cooling_enabled,
                        command=self.apply_cooling).pack(anchor="w")
        self.cooling_vars = []
        for title, value in [("稳定时间 (ms)", 300), ("不同光标数", 3), ("最小片段 (px)", 16)]:
            row = ttk.Frame(panel)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=title).pack(side="left")
            variable = tk.StringVar(value=str(value))
            ttk.Entry(row, textvariable=variable, width=7).pack(side="right")
            self.cooling_vars.append(variable)
        ttk.Button(panel, text="应用冷却参数", command=self.apply_cooling).pack(fill="x", pady=3)

        ttk.Separator(panel).pack(fill="x", pady=9)
        ttk.Label(panel, text="操作方法", font=("Microsoft YaHei UI", 12, "bold")).pack(anchor="w")
        ttk.Label(panel, text="左键添加锚点\n移动鼠标预览边缘\n右键撤销上一步\n沿物体完整绕行后闭合", justify="left").pack(anchor="w", pady=7)
        ttk.Label(panel, text="青色：已确认路径\n黄色：正在预览\n白点：人工锚点 / 橙点：自动锚点", justify="left", foreground="#475569").pack(anchor="w", pady=5)
        self.info = tk.StringVar(value="尚未载入图片")
        ttk.Label(panel, textvariable=self.info, justify="left").pack(anchor="w", pady=5)
        self.status = tk.StringVar(value="打开一张图片开始选取边缘。")
        ttk.Label(root, textvariable=self.status, padding=(12, 6)).pack(fill="x", side="bottom", before=content)

    def open_image(self):
        filename = filedialog.askopenfilename(title="打开图片", filetypes=[("图像文件", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("所有文件", "*.*")])
        if filename:
            try:
                with Image.open(filename) as image:
                    self.set_image(ImageOps.exif_transpose(image).convert("RGB"))
            except (OSError, ValueError) as error:
                messagebox.showerror("打开失败", str(error))

    def set_image(self, image):
        self.set_selection(Selection(image))
        self.status.set("左键点击目标边缘，设置起始锚点。")

    def set_selection(self, selection):
        self.selection = selection
        for variable, value in zip(self.weight_vars, self.selection.weights):
            variable.set(f"{value:g}")
        self.preview, self.cursor_point = [], None
        self.cooling.reset()
        self.draw_image()
        self.update_info()

    def open_project(self):
        filename = filedialog.askopenfilename(title="打开项目", filetypes=[("JSON 项目", "*.json")])
        if filename:
            try:
                selection, cooling, enabled = load_project(filename)
                self.cooling = cooling
                self.cooling_enabled.set(enabled)
                for variable, value in zip(self.cooling_vars, (cooling.hold_ms, cooling.min_positions, cooling.min_length)):
                    variable.set(str(value))
                self.set_selection(selection)
                self.status.set("已载入项目并恢复轮廓。")
            except (OSError, ValueError, KeyError, TypeError) as error:
                messagebox.showerror("打开项目失败", str(error))

    def save_project(self):
        if self.selection is None:
            return
        filename = filedialog.asksaveasfilename(title="保存项目", defaultextension=".json",
                                                filetypes=[("JSON 项目", "*.json")])
        if filename:
            try:
                save_project(self.selection, filename, self.cooling, self.cooling_enabled.get())
                self.status.set("已保存项目、原图、轮廓叠加图" + ("和二值蒙版。" if self.selection.closed else "。"))
            except OSError as error:
                messagebox.showerror("保存失败", str(error))

    def draw_image(self):
        self.canvas.delete("all")
        self.geometry = None
        if self.selection is None:
            self.canvas.create_text(self.canvas.winfo_width() / 2, self.canvas.winfo_height() / 2,
                                    text="打开图片后开始交互式轮廓选取", fill="#cbd5e1",
                                    font=("Microsoft YaHei UI", 13))
            return
        image = self.selection.image
        if self.selection.closed:
            tint = Image.blend(image, Image.new("RGB", image.size, "#36d3ca"), 0.27)
            image = Image.composite(tint, image, self.selection.mask())
        width, height = image.size
        scale = min(max(1, self.canvas.winfo_width() - 12) / width,
                    max(1, self.canvas.winfo_height() - 12) / height)
        dw, dh = max(1, round(width * scale)), max(1, round(height * scale))
        left = (self.canvas.winfo_width() - dw) / 2
        top = (self.canvas.winfo_height() - dh) / 2
        self.geometry = left, top, dw, dh
        self.photo = ImageTk.PhotoImage(image.resize((dw, dh), Image.Resampling.BILINEAR))
        self.canvas.create_image(left, top, image=self.photo, anchor="nw")
        self.draw_overlay()

    def image_point(self, x, y):
        if self.geometry is None:
            return None
        left, top, dw, dh = self.geometry
        if not (left <= x < left + dw and top <= y < top + dh):
            return None
        width, height = self.selection.image.size
        return int((x - left) * width / dw), int((y - top) * height / dh)

    def canvas_point(self, point):
        left, top, dw, dh = self.geometry
        width, height = self.selection.image.size
        return left + (point[0] + 0.5) * dw / width, top + (point[1] + 0.5) * dh / height

    def draw_path(self, path, color, width):
        if len(path) >= 2:
            coordinates = [c for point in path for c in self.canvas_point(point)]
            self.canvas.create_line(*coordinates, fill=color, width=width, tags="overlay")

    def draw_overlay(self):
        self.canvas.delete("overlay")
        if self.selection is None or self.geometry is None:
            return
        self.draw_path(self.selection.contour, "#13efdf", 2)
        self.draw_path(self.preview, "#ffd75a", 2)
        for point, kind in self.selection.anchors:
            x, y = self.canvas_point(point)
            color = "#ff963e" if kind == "auto" else "white"
            self.canvas.create_oval(x-3.5, y-3.5, x+3.5, y+3.5, fill=color, outline="#172b38", width=1, tags="overlay")

    def mouse_move(self, event):
        point = self.image_point(event.x, event.y)
        if point == self.cursor_point:
            return
        self.cursor_point = point
        self.preview = self.selection.preview(point) if point is not None else []
        if self.cooling_enabled.get():
            automatic = self.cooling.observe(self.preview)
            if automatic is not None:
                self.perform(lambda: self.selection.add_anchor(automatic, "auto"), "稳定片段已自动固定。")
                return
        self.draw_overlay()

    def clear_preview(self, event=None):
        self.cursor_point, self.preview = None, []
        self.cooling.reset()
        self.draw_overlay()

    def mouse_click(self, event):
        point = self.image_point(event.x, event.y)
        if point is not None:
            self.perform(lambda: self.selection.add_anchor(point), "锚点已确认，可以继续移动鼠标。")

    def update_info(self):
        if self.selection is None:
            self.info.set("尚未载入图片")
            return
        width, height = self.selection.image.size
        tree = self.selection.tree
        time = f"{tree.seconds * 1000:.1f} ms" if tree is not None else "—"
        manual = sum(kind == "manual" for _, kind in self.selection.anchors)
        auto = sum(kind == "auto" for _, kind in self.selection.anchors)
        state = "已闭合" if self.selection.closed else "选取中"
        self.info.set(f"图片 {width} × {height}\n人工锚点 {manual} / 自动 {auto}\n{state}  路径树 {time}")

    def perform(self, action, message):
        if self.selection is None:
            return
        self.status.set("正在计算，请稍候…")
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            action()
            self.preview, self.cursor_point = [], None
            self.cooling.reset()
            self.status.set(message)
        except ValueError as error:
            self.status.set(str(error))
        finally:
            self.root.configure(cursor="")
            self.draw_image()
            self.update_info()

    def undo(self):
        self.perform(lambda: self.selection.undo(), "已撤销最近一步。")

    def reset(self):
        self.perform(lambda: self.selection.reset(), "轮廓已重置。")

    def close_contour(self):
        self.perform(lambda: self.selection.close(), "轮廓已闭合，青色区域为选区。")

    def apply_weights(self):
        def change():
            self.selection.set_weights(tuple(float(var.get()) for var in self.weight_vars))
            for variable, value in zip(self.weight_vars, self.selection.weights):
                variable.set(f"{value:.5g}")
        self.perform(change, "代价权重已更新。")

    def preset(self, weights):
        for variable, weight in zip(self.weight_vars, weights):
            variable.set(str(weight))
        self.apply_weights()

    def apply_cooling(self):
        try:
            self.cooling = PathCooling(*(int(var.get()) for var in self.cooling_vars))
            self.status.set("路径冷却已启用。" if self.cooling_enabled.get() else "路径冷却已关闭。")
        except ValueError as error:
            self.cooling_enabled.set(False)
            self.status.set(str(error))


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
