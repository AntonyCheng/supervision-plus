# -*- coding: utf-8 -*-
"""
工具函数模块
"""

import cv2
import numpy as np
from PyQt6.QtCore import QSize
from PyQt6.QtGui import QImage


def cv2_to_qimage(frame: np.ndarray) -> QImage:
    """
    将 OpenCV BGR 图像转换为 PyQt6 QImage

    Args:
        frame: OpenCV 图像 (BGR格式)

    Returns:
        QImage 对象
    """
    if frame is None or len(frame) == 0:
        return QImage()

    # BGR 转 RGB
    rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 获取图像尺寸
    height, width, channels = rgb_image.shape
    bytes_per_line = channels * width

    # 创建 QImage
    q_image = QImage(
        rgb_image.data,
        width,
        height,
        bytes_per_line,
        QImage.Format.Format_RGB888
    )

    return q_image.copy()


def resize_frame_to_display(
    frame: np.ndarray,
    max_width: int,
    max_height: int,
    maintain_aspect: bool = True
) -> np.ndarray:
    """
    调整帧大小以适应显示区域

    Args:
        frame: 原始帧
        max_width: 最大宽度
        max_height: 最大高度
        maintain_aspect: 是否保持宽高比

    Returns:
        调整后的帧
    """
    if frame is None:
        return None

    height, width = frame.shape[:2]

    if not maintain_aspect:
        return cv2.resize(frame, (max_width, max_height))

    # 计算缩放比例
    width_ratio = max_width / width
    height_ratio = max_height / height
    ratio = min(width_ratio, height_ratio)

    new_width = int(width * ratio)
    new_height = int(height * ratio)

    return cv2.resize(frame, (new_width, new_height))


def draw_text_with_background(
    frame: np.ndarray,
    text: str,
    position: tuple,
    font=cv2.FONT_HERSHEY_SIMPLEX,
    font_scale: float = 1.0,
    text_color: tuple = (255, 255, 255),
    bg_color: tuple = (0, 0, 0),
    thickness: int = 2
) -> np.ndarray:
    """
    在帧上绘制带背景的文本

    Args:
        frame: 原始帧
        text: 文本内容
        position: 文本位置 (x, y)
        其他参数: 字体、颜色等

    Returns:
        绘制后的帧
    """
    text_size, _ = cv2.getTextSize(text, font, font_scale, thickness)
    text_w, text_h = text_size

    x, y = position
    cv2.rectangle(
        frame,
        (x, y - text_h - 5),
        (x + text_w + 5, y + 5),
        bg_color,
        -1
    )
    cv2.putText(
        frame,
        text,
        (x, y),
        font,
        font_scale,
        text_color,
        thickness
    )

    return frame


def format_fps(fps: float) -> str:
    """格式化 FPS 显示"""
    return f"{fps:.1f}"


def format_frame_info(frame_count: int, total_frames: int = None) -> str:
    """格式化帧信息"""
    if total_frames:
        return f"{frame_count}/{total_frames}"
    return str(frame_count)
