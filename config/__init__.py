# -*- coding: utf-8 -*-
"""
配置文件 - 管理应用配置参数
"""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class ModelConfig:
    """模型配置"""
    model_type: str = "yolo11"  # yolo8 或 yolo11
    model_path: Optional[str] = None  # 自定义模型路径
    confidence: float = 0.5  # 置信度阈值
    iou_threshold: float = 0.5  # IOU 阈值
    device: str = "cpu"  # 运行设备


@dataclass
class AnnotatorConfig:
    """标注器配置"""
    show_box: bool = True  # 显示检测框
    show_label: bool = True  # 显示标签
    show_heatmap: bool = False  # 显示热力图
    show_trace: bool = False  # 显示轨迹
    show_mask: bool = False  # 显示分割掩码
    show_duration: bool = False  # 显示目标持续时间
    box_thickness: int = 2  # 框的线宽
    box_style: str = "box"  # 框样式: box, round_box, corner, circle, triangle, ellipse, percentage_bar
    label_font_size: float = 0.5  # 标签字体大小


@dataclass
class TrackerConfig:
    """跟踪器配置"""
    enabled: bool = False  # 是否启用跟踪
    track_activation_threshold: float = 0.25  # 跟踪激活阈值
    lost_track_buffer: int = 30  # 丢失目标缓冲区
    minimum_matching_threshold: float = 0.8  # 最小匹配阈值


@dataclass
class ZoneConfig:
    """区域配置"""
    zone_type: str = "none"  # none, line, polygon
    zone_points: List[tuple] = None  # 区域点坐标

    def __post_init__(self):
        if self.zone_points is None:
            self.zone_points = []


@dataclass
class FilterConfig:
    """类别过滤配置"""
    enabled: bool = False  # 是否启用过滤
    selected_classes: List[int] = None  # 选中的类别 ID 列表

    def __post_init__(self):
        if self.selected_classes is None:
            self.selected_classes = []


@dataclass
class VideoConfig:
    """视频配置"""
    source_type: str = "file"  # file 或 stream
    file_path: Optional[str] = None  # 视频文件路径
    stream_url: Optional[str] = None  # 视频流地址
    skip_frames: int = 1  # 跳帧处理（每N帧处理一次）


class Config:
    """全局配置管理"""

    def __init__(self):
        self.model = ModelConfig()
        self.annotator = AnnotatorConfig()
        self.tracker = TrackerConfig()
        self.zone = ZoneConfig()
        self.video = VideoConfig()
        self.filter = FilterConfig()

    def reset(self):
        """重置所有配置为默认值"""
        self.model = ModelConfig()
        self.annotator = AnnotatorConfig()
        self.tracker = TrackerConfig()
        self.zone = ZoneConfig()
        self.video = VideoConfig()
        self.filter = FilterConfig()


# 全局配置实例
app_config = Config()
