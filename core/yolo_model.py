# -*- coding: utf-8 -*-
"""
YOLO 模型管理模块
"""

import numpy as np
from typing import Optional, List, Tuple
import logging

try:
    from ultralytics import YOLO
    import torch
except ImportError:
    YOLO = None
    torch = None

from config import ModelConfig

logger = logging.getLogger(__name__)


class YOLOModel:
    """YOLO 模型管理类"""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.model: Optional[YOLO] = None
        self.class_names: List[str] = []
        self.is_loaded: bool = False
        self.model_task: str = "detect"  # 检测模型任务类型

    def load(self, model_path: str) -> bool:
        """
        加载模型

        Args:
            model_path: 模型文件路径

        Returns:
            是否成功加载
        """
        if YOLO is None:
            logger.error("未安装 ultralytics 库，请运行: pip install ultralytics")
            return False

        try:
            self.model = YOLO(model_path)
            self.config.model_path = model_path

            # 获取模型任务类型
            if hasattr(self.model, 'task'):
                self.model_task = self.model.task
            else:
                self.model_task = "detect"

            # 获取类别名称
            if hasattr(self.model, 'names'):
                self.class_names = list(self.model.names.values())
            else:
                self.class_names = []

            self.is_loaded = True
            logger.info(f"模型加载成功，类别数: {len(self.class_names)}")
            return True

        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            self.is_loaded = False
            return False

    def predict(self, frame: np.ndarray) -> Optional['Results']:
        """
        执行推理

        Args:
            frame: 输入图像

        Returns:
            推理结果
        """
        if not self.is_loaded or self.model is None:
            logger.warning("模型未加载")
            return None

        try:
            # CPU 推理
            results = self.model(
                frame,
                conf=self.config.confidence,
                iou=self.config.iou_threshold,
                device=self.config.device,
                verbose=False
            )
            return results[0] if results else None

        except Exception as e:
            logger.error(f"推理失败: {e}")
            return None

    def update_config(self, confidence: float = None, iou_threshold: float = None):
        """更新模型配置"""
        if confidence is not None:
            self.config.confidence = confidence
        if iou_threshold is not None:
            self.config.iou_threshold = iou_threshold

    def get_class_names(self) -> List[str]:
        """获取类别名称列表"""
        return self.class_names

    def is_segment_model(self) -> bool:
        """判断是否为分割模型"""
        return self.model_task == "segment"

    def get_class_id_by_name(self, class_name: str) -> Optional[int]:
        """根据类别名称获取类别ID"""
        for idx, name in enumerate(self.class_names):
            if name.lower() == class_name.lower():
                return idx
        return None

    def unload(self):
        """卸载模型"""
        self.model = None
        self.is_loaded = False
        self.class_names = []
        logger.info("模型已卸载")
