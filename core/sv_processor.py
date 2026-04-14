# -*- coding: utf-8 -*-
"""
Supervision 处理模块 - 负责检测结果的标注、跟踪和统计
"""

import numpy as np
import cv2
from typing import Optional, List, Tuple
import logging

try:
    import supervision as sv
    from supervision.detection.core import Detections
    from supervision.tracker.byte_tracker.core import ByteTrack
except ImportError:
    sv = None
    ByteTrack = None

from config import AnnotatorConfig, TrackerConfig, ZoneConfig, FilterConfig

logger = logging.getLogger(__name__)


class SupervisionProcessor:
    """Supervision 处理核心类"""

    def __init__(
        self,
        annotator_config: AnnotatorConfig,
        tracker_config: TrackerConfig,
        zone_config: ZoneConfig,
        filter_config: FilterConfig = None,
        video_fps: float = 30.0
    ):
        self.annotator_config = annotator_config
        self.tracker_config = tracker_config
        self.zone_config = zone_config
        self.filter_config = filter_config or FilterConfig()
        self.video_fps = video_fps

        # 初始化标注器
        self._init_annotators()

        # 初始化跟踪器
        self._init_tracker()

        # 轨迹历史
        self.trace_history = {}

        # 区域统计
        self.zone_stats = {
            'line_crossing_in': 0,
            'line_crossing_out': 0,
            'zone_current': 0,
            'zone_total_enter': 0,
            'zone_total_exit': 0
        }

        # 目标计时：每个 tracker_id 的首次出现帧号
        self.track_start_frames = {}
        # 当前帧计数
        self.current_frame = 0

    def _init_annotators(self):
        """初始化标注器"""
        if sv is None:
            logger.error("未安装 supervision 库，请运行: pip install supervision")
            return

        thickness = self.annotator_config.box_thickness
        box_style = getattr(self.annotator_config, 'box_style', 'box')

        self.box_annotator = self._create_box_annotator(box_style, thickness)
        self.label_annotator = sv.LabelAnnotator()
        self.heatmap_annotator = sv.HeatMapAnnotator()
        # 轨迹：显式限制轨迹长度，避免无限累积
        self.trace_annotator = sv.TraceAnnotator(trace_length=30, thickness=thickness)
        self.mask_annotator = sv.MaskAnnotator()
        self.polygon_annotator = sv.PolygonAnnotator()

    def _create_box_annotator(self, box_style: str, thickness: int):
        """根据样式名称创建对应的检测框标注器"""
        if box_style == "box":
            return sv.BoxAnnotator(thickness=thickness)
        elif box_style == "round_box":
            return sv.RoundBoxAnnotator(thickness=thickness)
        elif box_style == "corner":
            return sv.BoxCornerAnnotator(thickness=thickness)
        elif box_style == "circle":
            return sv.CircleAnnotator()
        elif box_style == "triangle":
            return sv.TriangleAnnotator()
        elif box_style == "ellipse":
            return sv.EllipseAnnotator(thickness=thickness)
        elif box_style == "percentage_bar":
            return sv.PercentageBarAnnotator()
        else:
            return sv.BoxAnnotator(thickness=thickness)

    def _init_tracker(self):
        """初始化跟踪器"""
        if ByteTrack is None:
            return

        self.tracker = ByteTrack(
            track_activation_threshold=self.tracker_config.track_activation_threshold,
            lost_track_buffer=self.tracker_config.lost_track_buffer,
            minimum_matching_threshold=self.tracker_config.minimum_matching_threshold,
            frame_rate=30
        )

    def reset_tracker(self):
        """重置跟踪器状态"""
        if hasattr(self, 'tracker') and self.tracker:
            self.tracker.reset()
        self.trace_history = {}
        self.track_start_frames = {}
        self.current_frame = 0
        self.zone_stats = {
            'line_crossing_in': 0,
            'line_crossing_out': 0,
            'zone_current': 0,
            'zone_total_enter': 0,
            'zone_total_exit': 0
        }

    def update_annotator_config(self, config: AnnotatorConfig):
        """更新标注器配置"""
        self.annotator_config = config
        # 重新初始化标注器以应用新的线宽等配置
        self._init_annotators()

    def update_tracker_config(self, config: TrackerConfig):
        """更新跟踪器配置"""
        self.tracker_config = config
        self._init_tracker()

    def update_zone_config(self, config: ZoneConfig):
        """更新区域配置"""
        self.zone_config = config
        self.reset_zone_stats()

    def reset_zone_stats(self):
        """重置区域统计"""
        self.zone_stats = {
            'line_crossing_in': 0,
            'line_crossing_out': 0,
            'zone_current': 0,
            'zone_total_enter': 0,
            'zone_total_exit': 0
        }

    def filter_detections(self, detections: Detections) -> Detections:
        """
        根据类别过滤检测结果

        Args:
            detections: 检测结果

        Returns:
            过滤后的检测结果
        """
        if not self.filter_config.enabled:
            return detections

        if len(detections) == 0:
            return detections

        # 如果没有选中任何类别，返回空检测结果
        if not self.filter_config.selected_classes:
            return sv.Detections(
                xyxy=np.empty((0, 4), dtype=np.float64),
                mask=np.empty((0, *detections.orig_shape), dtype=np.uint8) if detections.mask is not None else None,
                class_id=np.array([], dtype=np.int32),
                confidence=np.array([], dtype=np.float64),
                tracker_id=None
            )

        try:
            mask = np.isin(detections.class_id, self.filter_config.selected_classes)
            filtered_detections = detections[mask]
            return filtered_detections
        except Exception as e:
            logger.error(f"过滤检测结果失败: {e}")
            return detections

    def update_filter_config(self, config: FilterConfig):
        """更新过滤配置"""
        self.filter_config = config

    def convert_yolo_result(self, yolo_result) -> Optional[Detections]:
        """
        将 YOLO 结果转换为 Supervision Detections 格式

        Args:
            yolo_result: YOLO 推理结果

        Returns:
            Supervision Detections 对象
        """
        if sv is None or yolo_result is None:
            return None

        try:
            detections = sv.Detections.from_ultralytics(yolo_result)
            return detections
        except Exception as e:
            logger.error(f"转换检测结果失败: {e}")
            return None

    def track_detections(self, detections: Detections) -> Detections:
        """
        对检测结果进行跟踪

        Args:
            detections: 检测结果

        Returns:
            带跟踪ID的检测结果
        """
        if not self.tracker_config.enabled:
            return detections

        if not hasattr(self, 'tracker') or self.tracker is None:
            return detections

        try:
            tracked_detections = self.tracker.update_with_detections(detections)
            return tracked_detections
        except Exception as e:
            logger.error(f"跟踪失败: {e}")
            return detections

    def process(
        self,
        frame: np.ndarray,
        detections: Detections,
        class_names: List[str]
    ) -> Tuple[np.ndarray, dict]:
        """
        处理帧，执行所有选中的标注功能

        Args:
            frame: 原始帧
            detections: 检测结果
            class_names: 类别名称列表

        Returns:
            (处理后的帧, 统计信息)
        """
        stats = self._collect_stats(detections)

        # 先应用类别过滤和跟踪（不需要帧数据）
        detections = self.filter_detections(detections)
        if self.tracker_config.enabled:
            detections = self.track_detections(detections)
            # 记录新出现的跟踪目标首次帧号
            if hasattr(detections, 'tracker_id') and detections.tracker_id is not None:
                self._update_track_start_frames(detections)
        self.current_frame += 1

        # 如果没有任何标注需求，直接返回原帧
        needs_annotation = (
            self.annotator_config.show_heatmap or
            self.annotator_config.show_trace or
            self.annotator_config.show_box or
            self.annotator_config.show_label or
            self.annotator_config.show_mask or
            (self.zone_config.zone_type != "none" and self.zone_config.zone_points)
        )
        # 计时显示依赖标签，也算作标注需求
        if self.annotator_config.show_duration:
            needs_annotation = True
        if not needs_annotation:
            return frame.copy(), stats

        # 如果过滤后无检测结果且无热力图/轨迹，只返回区域信息
        if len(detections) == 0 and not self.annotator_config.show_heatmap:
            annotated_frame = self._draw_zone_overlay(frame)
            stats = self._update_zone_stats(detections, stats)
            return annotated_frame, stats

        # 统一复制一次帧，后续标注器原地修改
        annotated_frame = frame.copy()

        # 应用热力图（如果启用）
        if self.annotator_config.show_heatmap:
            annotated_frame = self.heatmap_annotator.annotate(
                scene=annotated_frame,
                detections=detections
            )

        # 应用轨迹（如果启用）- 需要启用跟踪器且有tracker_id
        if (self.annotator_config.show_trace and self.tracker_config.enabled
                and hasattr(detections, 'tracker_id') and detections.tracker_id is not None):
            annotated_frame = self.trace_annotator.annotate(
                scene=annotated_frame,
                detections=detections
            )

        # 应用检测框
        if self.annotator_config.show_box:
            annotated_frame = self.box_annotator.annotate(
                scene=annotated_frame,
                detections=detections
            )

        # 应用标签
        if self.annotator_config.show_label and len(detections) > 0:
            labels = self._generate_labels(detections, class_names)
            annotated_frame = self.label_annotator.annotate(
                scene=annotated_frame,
                detections=detections,
                labels=labels
            )

        # 应用分割掩码
        if self.annotator_config.show_mask:
            annotated_frame = self.mask_annotator.annotate(
                scene=annotated_frame,
                detections=detections
            )

        # 绘制区域/线条（如果有）
        annotated_frame = self._draw_zone_overlay(annotated_frame)

        # 区域统计
        stats = self._update_zone_stats(detections, stats)

        return annotated_frame, stats

    def _generate_labels(
        self,
        detections: Detections,
        class_names: List[str]
    ) -> List[str]:
        """生成标签文本"""
        if len(detections) == 0:
            return []

        # 批量获取类别名称
        class_ids = detections.class_id
        confidences = detections.confidence

        # 使用 numpy 向量化处理
        valid_mask = class_ids < len(class_names)
        names = np.where(
            valid_mask,
            np.array(class_names, dtype=object)[class_ids],
            np.array([f"class_{cid}" for cid in class_ids], dtype=object)
        )

        # 格式化置信度
        conf_strs = np.array([f"{c:.2f}" for c in confidences], dtype=object)

        # 跟踪ID处理
        if hasattr(detections, 'tracker_id') and detections.tracker_id is not None:
            tracker_ids = detections.tracker_id
            mask = tracker_ids >= 0

            # 基础标签格式: "#id name conf"
            base_labels = np.empty(len(detections), dtype=object)
            base_labels[mask] = "#" + tracker_ids[mask].astype(str) + " " + names[mask] + " " + conf_strs[mask]
            base_labels[~mask] = names[~mask] + " " + conf_strs[~mask]

            # 追加持续时间（如果启用计时）
            if self.annotator_config.show_duration:
                durations = self._get_track_durations(tracker_ids)
                labels = np.empty(len(detections), dtype=object)
                labels[mask] = base_labels[mask] + " " + durations[mask]
                labels[~mask] = base_labels[~mask]
            else:
                labels = base_labels
        else:
            labels = names + " " + conf_strs

        return labels.tolist()

    def _update_track_start_frames(self, detections: Detections):
        """记录新出现的跟踪目标首次帧号"""
        if not hasattr(detections, 'tracker_id') or detections.tracker_id is None:
            return
        for tid in detections.tracker_id:
            if tid >= 0 and tid not in self.track_start_frames:
                self.track_start_frames[tid] = self.current_frame

    def _get_track_durations(self, tracker_ids) -> np.ndarray:
        """计算每个跟踪目标的持续时间，返回 MM:SS 格式数组"""
        fps = getattr(self, 'video_fps', 30)
        durations = np.empty(len(tracker_ids), dtype=object)
        for i, tid in enumerate(tracker_ids):
            if tid >= 0 and tid in self.track_start_frames:
                elapsed_frames = self.current_frame - self.track_start_frames[tid]
                seconds = elapsed_frames / fps
                minutes = int(seconds // 60)
                secs = int(seconds % 60)
                durations[i] = f"{minutes:02d}:{secs:02d}"
            else:
                durations[i] = "00:00"
        return durations

    def _collect_stats(self, detections: Detections) -> dict:
        """收集统计信息"""
        stats = {
            'total_detections': len(detections),
            'detections_by_class': {}
        }

        if len(detections) > 0 and hasattr(detections, 'class_id'):
            unique, counts = np.unique(detections.class_id, return_counts=True)
            for class_id, count in zip(unique, counts):
                if len(class_names_c := []) and class_id < len(class_names_c):
                    class_name = class_names_c[class_id]
                else:
                    class_name = f"class_{class_id}"
                stats['detections_by_class'][class_name] = int(count)

        return stats

    def _update_zone_stats(self, detections: Detections, stats: dict) -> dict:
        """更新区域统计"""
        if not hasattr(detections, 'tracker_id') or detections.tracker_id is None:
            stats['zone_stats'] = self.zone_stats.copy()
            return stats

        zone_type = self.zone_config.zone_type
        zone_points = self.zone_config.zone_points

        if zone_type == "none" or not zone_points:
            stats['zone_stats'] = self.zone_stats.copy()
            return stats

        # 遍历每个检测目标
        for i, tracker_id in enumerate(detections.tracker_id):
            if tracker_id < 0:
                continue

            # 获取检测框中心点
            x1, y1, x2, y2 = detections.xyxy[i]
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            center = (center_x, center_y)

            # 获取上一帧位置
            if tracker_id not in self.trace_history:
                self.trace_history[tracker_id] = {
                    'last_center': center,
                    'in_zone': False,
                    'crossed_line': False
                }
                self.trace_history[tracker_id]['in_zone'] = self._is_point_in_zone(center, zone_points, zone_type)
                continue

            history = self.trace_history[tracker_id]
            last_center = history['last_center']

            if zone_type == "line":
                # 越线检测
                direction = self._check_line_crossing(last_center, center, zone_points)
                if direction == "in":
                    self.zone_stats['line_crossing_in'] += 1
                elif direction == "out":
                    self.zone_stats['line_crossing_out'] += 1

            elif zone_type == "polygon":
                # 区域检测
                was_in_zone = history['in_zone']
                is_in_zone = self._is_point_in_zone(center, zone_points, zone_type)

                if not was_in_zone and is_in_zone:
                    self.zone_stats['zone_total_enter'] += 1
                elif was_in_zone and not is_in_zone:
                    self.zone_stats['zone_total_exit'] += 1

                history['in_zone'] = is_in_zone

            # 更新历史位置
            history['last_center'] = center

        # 计算当前区域内的目标数量
        if zone_type == "polygon" and zone_points:
            in_zone_count = sum(1 for h in self.trace_history.values() if h.get('in_zone', False))
            self.zone_stats['zone_current'] = in_zone_count

        stats['zone_stats'] = self.zone_stats.copy()
        return stats

    def _is_point_in_zone(self, point: Tuple[float, float], zone_points: list, zone_type: str) -> bool:
        """检查点是否在区域内"""
        import cv2
        if zone_type == "line":
            return False
        if len(zone_points) < 3:
            return False
        polygon = np.array(zone_points, dtype=np.int32)
        return cv2.pointPolygonTest(polygon, point, False) >= 0

    def _check_line_crossing(
        self,
        old_center: Tuple[float, float],
        new_center: Tuple[float, float],
        line_points: list
    ) -> Optional[str]:
        """检测越线方向"""
        if len(line_points) < 2:
            return None

        line_start = np.array(line_points[0])
        line_end = np.array(line_points[-1])
        old_pt = np.array(old_center)
        new_pt = np.array(new_center)

        # 向量叉积判断方向
        line_vec = line_end - line_start
        old_vec = old_pt - line_start
        new_vec = new_pt - line_start

        cross_old = np.cross(line_vec, old_vec)
        cross_new = np.cross(line_vec, new_vec)

        if cross_old * cross_new < 0:
            move_dir = new_pt - old_pt
            if np.cross(line_vec, move_dir) > 0:
                return "in"
            else:
                return "out"
        return None

    def _draw_zone_overlay(self, frame: np.ndarray) -> np.ndarray:
        """在帧上绘制区域/线条"""
        zone_type = self.zone_config.zone_type
        zone_points = self.zone_config.zone_points

        if zone_type == "none" or not zone_points:
            return frame

        result = frame.copy()

        if zone_type == "line" and len(zone_points) >= 2:
            cv2.line(result, zone_points[0], zone_points[1], (0, 255, 0), 2)
            cv2.circle(result, zone_points[0], 8, (0, 255, 0), -1)
            cv2.circle(result, zone_points[1], 8, (0, 255, 0), -1)
            in_count = self.zone_stats.get('line_crossing_in', 0)
            out_count = self.zone_stats.get('line_crossing_out', 0)
            cv2.putText(result, f"IN: {in_count}  OUT: {out_count}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        elif zone_type == "polygon" and len(zone_points) >= 3:
            pts = np.array(zone_points, dtype=np.int32)
            overlay = result.copy()
            cv2.fillPoly(overlay, [pts], (255, 0, 0))
            cv2.addWeighted(overlay, 0.3, result, 0.7, 0, result)
            cv2.polylines(result, [pts], True, (255, 0, 0), 2)
            enter_count = self.zone_stats.get('zone_total_enter', 0)
            exit_count = self.zone_stats.get('zone_total_exit', 0)
            current = self.zone_stats.get('zone_current', 0)
            cv2.putText(result, f"IN: {enter_count}  OUT: {exit_count}  NOW: {current}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        return result


class AnnotatorFactory:
    """标注器工厂类"""

    @staticmethod
    def create_box_annotator(
        thickness: int = 2,
        color: Tuple[int, int, int] = (0, 255, 0)
    ) -> sv.BoxAnnotator:
        """创建矩形框标注器"""
        return sv.BoxAnnotator(thickness=thickness, color=color)

    @staticmethod
    def create_round_box_annotator(
        thickness: int = 2,
        color: Tuple[int, int, int] = (0, 255, 0)
    ) -> sv.RoundBoxAnnotator:
        """创建圆角框标注器"""
        return sv.RoundBoxAnnotator(thickness=thickness, color=color)

    @staticmethod
    def create_label_annotator(
        text_scale: float = 0.5,
        text_thickness: int = 1
    ) -> sv.LabelAnnotator:
        """创建标签标注器"""
        return sv.LabelAnnotator(
            text_scale=text_scale,
            text_thickness=text_thickness
        )

    @staticmethod
    def create_heatmap_annotator(
        radius: int = 10,
        sigma: float = 2.0,
        opacity: float = 0.5
    ) -> sv.HeatMapAnnotator:
        """创建热力图标注器"""
        return sv.HeatMapAnnotator(
            radius=radius,
            sigma=sigma,
            opacity=opacity
        )

    @staticmethod
    def create_trace_annotator(
        position: sv.Position = sv.Position.TOP_CENTER,
        trace_length: int = 30,
        thickness: int = 2
    ) -> sv.TraceAnnotator:
        """创建轨迹标注器"""
        return sv.TraceAnnotator(
            position=position,
            trace_length=trace_length,
            thickness=thickness
        )
