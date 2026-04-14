# -*- coding: utf-8 -*-
"""
YOLO + Supervision 可视化工具 - 主界面
"""

import sys
import logging
import time
from typing import Optional

import cv2
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QGroupBox, QLabel, QPushButton, QSlider, QCheckBox,
    QRadioButton, QLineEdit, QTextEdit, QComboBox,
    QFileDialog, QMessageBox, QFrame, QSizePolicy, QScrollArea
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSize
from PyQt6.QtGui import QImage, QPixmap, QFont

from config import app_config, AnnotatorConfig, TrackerConfig, ZoneConfig, VideoConfig, ModelConfig, FilterConfig
from core.video_source import VideoSource
from core.yolo_model import YOLOModel
from core.sv_processor import SupervisionProcessor
from utils.cv_utils import cv2_to_qimage, resize_frame_to_display

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoThread(QThread):
    """视频处理线程"""
    frame_ready = pyqtSignal(np.ndarray)  # 处理后的帧准备好
    stats_ready = pyqtSignal(dict)  # 统计信息准备好
    error_occurred = pyqtSignal(str)  # 错误发生
    finished = pyqtSignal()  # 处理完成

    def __init__(self, parent=None):
        super().__init__(parent)
        self.running = False
        self.paused = False
        self.video_source = VideoSource()
        self.yolo_model = YOLOModel(app_config.model)
        self.sv_processor = SupervisionProcessor(
            app_config.annotator,
            app_config.tracker,
            app_config.zone,
            app_config.filter,
            video_fps=getattr(self.video_source, 'fps', 30.0) or 30.0
        )
        self.frame_count = 0
        self.skip_frames = 1
        self.last_process_time = 0
        self.processing_fps = 0

    def open_source(self, source_type: str, source_path: str) -> bool:
        """打开视频源"""
        try:
            if source_type == "file":
                success = self.video_source.open_file(source_path)
            else:
                success = self.video_source.open_stream(source_path)

            if success:
                app_config.video.source_type = source_type
                if source_type == "file":
                    app_config.video.file_path = source_path
                else:
                    app_config.video.stream_url = source_path
                self.sv_processor.video_fps = getattr(self.video_source, 'fps', 30.0) or 30.0
            return success
        except Exception as e:
            logger.error(f"打开视频源失败: {e}")
            self.error_occurred.emit(str(e))
            return False

    def load_model(self, model_path: str) -> bool:
        """加载模型，返回是否是分割模型"""
        success = self.yolo_model.load(model_path)
        if success:
            return self.yolo_model.is_segment_model()
        return False

    def run(self):
        """线程主循环"""
        self.running = True
        self.paused = False
        self.frame_count = 0

        logger.info("视频处理线程启动")

        while self.running:
            if self.paused:
                time.sleep(0.05)
                continue

            # 跳帧处理
            ret, frame = self.video_source.grab_frame(self.skip_frames)

            if not ret:
                if self.video_source.source_type == "stream":
                    # 流断开，短暂等待后重试
                    time.sleep(1)
                    continue
                else:
                    # 视频播放结束
                    logger.info("视频播放结束")
                    break

            self.frame_count += 1

            # YOLO 推理
            yolo_result = self.yolo_model.predict(frame)

            if yolo_result is not None:
                # 转换检测结果
                detections = self.sv_processor.convert_yolo_result(yolo_result)

                if detections is not None:
                    # Supervision 处理
                    annotated_frame, stats = self.sv_processor.process(
                        frame,
                        detections,
                        self.yolo_model.get_class_names()
                    )

                    # 添加 FPS 信息
                    current_time = time.time()
                    if self.last_process_time > 0:
                        self.processing_fps = 1.0 / (current_time - self.last_process_time)
                    self.last_process_time = current_time

                    stats['processing_fps'] = self.processing_fps
                    stats['frame_number'] = self.frame_count
                    stats['video_fps'] = self.video_source.fps

                    # 发送信号
                    self.frame_ready.emit(annotated_frame)
                    self.stats_ready.emit(stats)
            else:
                # 没有检测结果，也发送原始帧
                self.frame_ready.emit(frame)

        self.running = False
        self.finished.emit()
        logger.info("视频处理线程结束")

    def pause(self):
        """暂停"""
        self.paused = True

    def resume(self):
        """继续"""
        self.paused = False

    def stop(self):
        """停止"""
        self.running = False
        self.video_source.close()

    def restart(self):
        """重新开始"""
        self.video_source.restart()
        self.frame_count = 0
        self.sv_processor.reset_tracker()

    def set_skip_frames(self, skip: int):
        """设置跳帧数"""
        self.skip_frames = max(1, skip)

    def update_config(self):
        """更新配置"""
        self.yolo_model.update_config(
            confidence=app_config.model.confidence,
            iou_threshold=app_config.model.iou_threshold
        )
        self.sv_processor.update_annotator_config(app_config.annotator)
        self.sv_processor.update_tracker_config(app_config.tracker)
        self.sv_processor.update_zone_config(app_config.zone)
        self.sv_processor.update_filter_config(app_config.filter)


class ControlPanel(QWidget):
    """控制面板"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = parent
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        self.setMinimumWidth(350)
        self.setMaximumWidth(400)

        main_layout = QVBoxLayout()
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)

        # 1. 输入源设置
        input_group = self._create_input_group()
        main_layout.addWidget(input_group)

        # 2. 模型选择
        model_group = self._create_model_group()
        main_layout.addWidget(model_group)

        # 3. 检测参数
        detect_group = self._create_detection_group()
        main_layout.addWidget(detect_group)

        # 4. 标注器设置
        annotator_group = self._create_annotator_group()
        main_layout.addWidget(annotator_group)

        # 5. 跟踪器设置
        tracker_group = self._create_tracker_group()
        main_layout.addWidget(tracker_group)

        # 6. 类别过滤设置
        filter_group = self._create_class_filter_group()
        main_layout.addWidget(filter_group)

        # 7. 播放控制
        playback_group = self._create_playback_group()
        main_layout.addWidget(playback_group)

        main_layout.addStretch()

        self.setLayout(main_layout)

    def _create_input_group(self) -> QGroupBox:
        """创建输入源分组"""
        group = QGroupBox("输入源")
        layout = QVBoxLayout()

        # 输入类型选择
        type_layout = QHBoxLayout()
        self.file_radio = QRadioButton("视频文件")
        self.file_radio.setChecked(True)
        self.stream_radio = QRadioButton("视频流")
        type_layout.addWidget(self.file_radio)
        type_layout.addWidget(self.stream_radio)
        type_layout.addStretch()
        layout.addLayout(type_layout)

        # 文件选择
        file_layout = QHBoxLayout()
        self.file_path_edit = QLineEdit()
        self.file_path_edit.setPlaceholderText("选择视频文件...")
        self.file_browse_btn = QPushButton("浏览")
        self.file_browse_btn.clicked.connect(self.browse_file)
        self.file_browse_btn.setMaximumWidth(60)
        file_layout.addWidget(self.file_path_edit, 1)
        file_layout.addWidget(self.file_browse_btn)
        layout.addLayout(file_layout)

        # 流地址输入
        stream_layout = QHBoxLayout()
        self.stream_url_edit = QLineEdit()
        self.stream_url_edit.setPlaceholderText("rtsp://...")
        stream_layout.addWidget(self.stream_url_edit)
        layout.addLayout(stream_layout)

        # 切换信号
        self.file_radio.toggled.connect(self._on_source_type_changed)
        self.stream_radio.toggled.connect(self._on_source_type_changed)
        self._on_source_type_changed()  # 初始化状态

        group.setLayout(layout)
        return group

    def _create_model_group(self) -> QGroupBox:
        """创建模型选择分组"""
        group = QGroupBox("模型选择")
        layout = QVBoxLayout()

        # 模型路径
        path_layout = QHBoxLayout()
        self.model_path_edit = QLineEdit()
        self.model_path_edit.setPlaceholderText("请选择或输入模型文件路径 (.pt / .onnx)...")
        model_browse_btn = QPushButton("浏览")
        model_browse_btn.clicked.connect(self.browse_model)
        model_browse_btn.setMaximumWidth(60)
        path_layout.addWidget(self.model_path_edit, 1)
        path_layout.addWidget(model_browse_btn)
        layout.addLayout(path_layout)

        # 模型信息
        self.model_info_label = QLabel("模型未加载")
        self.model_info_label.setStyleSheet("color: gray;")
        layout.addWidget(self.model_info_label)

        group.setLayout(layout)
        return group

    def _create_detection_group(self) -> QGroupBox:
        """创建检测参数分组"""
        group = QGroupBox("检测参数")
        layout = QVBoxLayout()

        # 置信度
        conf_layout = QHBoxLayout()
        conf_label = QLabel("置信度")
        conf_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        conf_layout.addWidget(conf_label)
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setMinimum(0)
        self.conf_slider.setMaximum(100)
        self.conf_slider.setValue(int(app_config.model.confidence * 100))
        self.conf_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.conf_value_label = QLabel(f"{app_config.model.confidence:.2f}")
        self.conf_value_label.setFixedWidth(40)
        self.conf_value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.conf_slider.valueChanged.connect(
            lambda v: self._on_conf_changed(v)
        )
        conf_layout.addWidget(self.conf_slider, 1)
        conf_layout.addWidget(self.conf_value_label)
        layout.addLayout(conf_layout)

        # 跳帧设置
        skip_layout = QHBoxLayout()
        skip_label = QLabel("跳帧")
        skip_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        skip_layout.addWidget(skip_label)
        self.skip_slider = QSlider(Qt.Orientation.Horizontal)
        self.skip_slider.setMinimum(1)
        self.skip_slider.setMaximum(10)
        self.skip_slider.setValue(1)
        self.skip_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.skip_value_label = QLabel("1")
        self.skip_value_label.setFixedWidth(30)
        self.skip_value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.skip_slider.valueChanged.connect(
            lambda v: self._on_skip_changed(v)
        )
        skip_layout.addWidget(self.skip_slider, 1)
        skip_layout.addWidget(self.skip_value_label)
        layout.addLayout(skip_layout)

        group.setLayout(layout)
        return group

    def _create_annotator_group(self) -> QGroupBox:
        """创建标注器设置分组"""
        group = QGroupBox("标注器")
        layout = QVBoxLayout()

        # 第一行
        row1_layout = QHBoxLayout()
        self.show_box_cb = QCheckBox("检测框")
        self.show_box_cb.setChecked(app_config.annotator.show_box)
        self.show_box_cb.stateChanged.connect(self._on_annotator_changed)
        row1_layout.addWidget(self.show_box_cb)

        self.show_label_cb = QCheckBox("标签")
        self.show_label_cb.setChecked(app_config.annotator.show_label)
        self.show_label_cb.stateChanged.connect(self._on_annotator_changed)
        row1_layout.addWidget(self.show_label_cb)
        layout.addLayout(row1_layout)

        # 第二行
        row2_layout = QHBoxLayout()
        self.show_heatmap_cb = QCheckBox("热力图")
        self.show_heatmap_cb.setChecked(app_config.annotator.show_heatmap)
        self.show_heatmap_cb.stateChanged.connect(self._on_annotator_changed)
        row2_layout.addWidget(self.show_heatmap_cb)

        self.show_trace_cb = QCheckBox("轨迹线")
        self.show_trace_cb.setChecked(app_config.annotator.show_trace)
        self.show_trace_cb.stateChanged.connect(self._on_trace_changed)
        row2_layout.addWidget(self.show_trace_cb)

        self.show_duration_cb = QCheckBox("计时器")
        self.show_duration_cb.setChecked(app_config.annotator.show_duration)
        self.show_duration_cb.stateChanged.connect(self._on_duration_changed)
        row2_layout.addWidget(self.show_duration_cb)
        layout.addLayout(row2_layout)

        # 第三行
        row3_layout = QHBoxLayout()
        self.show_mask_cb = QCheckBox("分割掩码")
        self.show_mask_cb.setChecked(app_config.annotator.show_mask)
        self.show_mask_cb.stateChanged.connect(self._on_annotator_changed)
        self.show_mask_cb.hide()  # 默认隐藏，根据模型类型决定是否显示
        row3_layout.addWidget(self.show_mask_cb)
        row3_layout.addStretch()
        layout.addLayout(row3_layout)

        # 第四行 - 框样式选择
        row4_layout = QHBoxLayout()
        style_label = QLabel("框样式")
        style_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        row4_layout.addWidget(style_label)

        self.box_style_combo = QComboBox()
        self.box_style_combo.setMinimumWidth(160)
        self.box_style_combo.addItems([
            "标准框", "圆角框", "四角框", "圆框", "三角",
            "椭圆", "百分比条"
        ])
        # 设置当前值
        box_style = getattr(app_config.annotator, 'box_style', 'box')
        style_map = {
            "box": 0, "round_box": 1, "corner": 2, "circle": 3,
            "triangle": 4, "ellipse": 5, "percentage_bar": 6
        }
        self.box_style_combo.setCurrentIndex(style_map.get(box_style, 0))
        self.box_style_combo.currentIndexChanged.connect(self._on_box_style_changed)
        row4_layout.addWidget(self.box_style_combo)
        row4_layout.addStretch()
        layout.addLayout(row4_layout)

        group.setLayout(layout)
        return group

    def set_mask_visible(self, visible: bool):
        """设置分割掩码选项是否显示（根据模型类型）"""
        if visible:
            self.show_mask_cb.show()
        else:
            self.show_mask_cb.hide()
            self.show_mask_cb.setChecked(False)

    def _create_tracker_group(self) -> QGroupBox:
        """创建跟踪器设置分组"""
        group = QGroupBox("跟踪器")
        layout = QVBoxLayout()

        # 启用跟踪
        self.enable_tracker_cb = QCheckBox("启用目标跟踪 (ByteTrack)")
        self.enable_tracker_cb.setChecked(app_config.tracker.enabled)
        self.enable_tracker_cb.stateChanged.connect(self._on_tracker_changed)
        layout.addWidget(self.enable_tracker_cb)

        group.setLayout(layout)
        return group

    def _create_class_filter_group(self) -> QGroupBox:
        """创建类别过滤分组"""
        group = QGroupBox("类别过滤")
        main_layout = QVBoxLayout()

        # 启用过滤开关
        self.enable_filter_cb = QCheckBox("启用类别过滤")
        self.enable_filter_cb.setChecked(app_config.filter.enabled)
        self.enable_filter_cb.stateChanged.connect(self._on_filter_enabled_changed)
        main_layout.addWidget(self.enable_filter_cb)

        # 搜索框
        search_layout = QHBoxLayout()
        self.filter_search = QLineEdit()
        self.filter_search.setPlaceholderText("搜索类别名称...")
        self.filter_search.textChanged.connect(self._on_filter_search_changed)
        self.filter_search.setEnabled(app_config.filter.enabled)
        search_layout.addWidget(self.filter_search)

        # 清除搜索按钮
        clear_search_btn = QPushButton("×")
        clear_search_btn.setFixedWidth(30)
        clear_search_btn.clicked.connect(self._on_clear_search)
        clear_search_btn.setEnabled(app_config.filter.enabled)
        search_layout.addWidget(clear_search_btn)
        self._clear_search_btn = clear_search_btn
        main_layout.addLayout(search_layout)

        # 全选/取消全选按钮
        btn_layout = QHBoxLayout()
        self.select_all_btn = QPushButton("全选")
        self.select_all_btn.clicked.connect(self._on_select_all)
        self.select_all_btn.setEnabled(app_config.filter.enabled)
        self.select_all_btn.setMaximumWidth(80)

        self.deselect_all_btn = QPushButton("取消全选")
        self.deselect_all_btn.clicked.connect(self._on_deselect_all)
        self.deselect_all_btn.setEnabled(app_config.filter.enabled)
        self.deselect_all_btn.setMaximumWidth(80)

        self.filter_count_label = QLabel("已选择: 0/0")
        self.filter_count_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.filter_count_label.setStyleSheet("color: #666;")
        btn_layout.addWidget(self.select_all_btn)
        btn_layout.addWidget(self.deselect_all_btn)
        btn_layout.addWidget(self.filter_count_label)
        main_layout.addLayout(btn_layout)

        # 类别标签容器（流式布局）
        self.filter_container = QWidget()
        self.filter_layout = QVBoxLayout()
        self.filter_layout.setSpacing(4)
        self.filter_container.setLayout(self.filter_layout)
        self.filter_container.setMaximumHeight(150)
        self.filter_container.setStyleSheet("QWidget { border: 1px solid #ddd; border-radius: 3px; padding: 5px; background-color: #fafafa; }")
        main_layout.addWidget(self.filter_container)

        group.setLayout(main_layout)
        return group

    def set_filter_enabled(self, enabled: bool):
        """设置过滤功能启用状态"""
        self.enable_filter_cb.setChecked(enabled)
        app_config.filter.enabled = enabled
        self.filter_search.setEnabled(enabled)
        self._clear_search_btn.setEnabled(enabled)
        self.select_all_btn.setEnabled(enabled)
        self.deselect_all_btn.setEnabled(enabled)
        self._update_filter_buttons()

    def update_class_filter(self, class_names: list):
        """
        更新类别过滤按钮

        Args:
            class_names: 类别名称列表
        """
        # 清空现有按钮
        while self.filter_layout.count():
            child = self.filter_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        self._class_buttons = {}  # class_id -> QPushButton
        self._class_names = class_names
        self._search_text = ""

        if not class_names:
            no_class_label = QLabel("（未加载模型）")
            no_class_label.setStyleSheet("color: gray; padding: 5px;")
            self.filter_layout.addWidget(no_class_label)
            self.filter_count_label.setText("已选择: 0/0")
            return

        # 创建流式布局包装器
        flow_widget = QWidget()
        flow_layout = QVBoxLayout()
        flow_layout.setSpacing(4)
        flow_layout.setContentsMargins(0, 0, 0, 0)

        current_row = QHBoxLayout()
        current_row.setSpacing(4)

        for class_id, class_name in enumerate(class_names):
            btn = QPushButton(class_name)
            btn.setCheckable(True)
            btn.setChecked(False)  # 默认全不选
            btn.setStyleSheet(self._get_class_button_style(False))
            btn.clicked.connect(lambda checked, cid=class_id: self._on_class_button_clicked(cid, checked))
            btn.setMaximumWidth(80)
            btn.setMaximumHeight(24)

            self._class_buttons[class_id] = btn

            current_row.addWidget(btn)

            # 每行放5个按钮
            if (class_id + 1) % 5 == 0:
                flow_layout.addLayout(current_row)
                current_row = QHBoxLayout()
                current_row.setSpacing(4)

        # 添加最后一行
        if current_row.count() > 0:
            flow_layout.addLayout(current_row)

        flow_widget.setLayout(flow_layout)
        scroll = QScrollArea()
        scroll.setWidget(flow_widget)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.filter_layout.addWidget(scroll)

        self._update_filter_count()
        self._update_filter_buttons()

    def _get_class_button_style(self, checked: bool) -> str:
        """获取类别按钮样式"""
        if checked:
            return """
                QPushButton {
                    background-color: #4CAF50;
                    color: white;
                    border: none;
                    border-radius: 4px;
                    padding: 4px 8px;
                    font-size: 12px;
                }
                QPushButton:hover {
                    background-color: #45a049;
                }
            """
        else:
            return """
                QPushButton {
                    background-color: #e0e0e0;
                    color: #333;
                    border: none;
                    border-radius: 4px;
                    padding: 4px 8px;
                    font-size: 12px;
                }
                QPushButton:hover {
                    background-color: #d0d0d0;
                }
            """

    def _update_filter_count(self):
        """更新选中计数"""
        total = len(self._class_buttons)
        selected = sum(1 for btn in self._class_buttons.values() if btn.isChecked())
        self.filter_count_label.setText(f"已选择: {selected}/{total}")

    def _update_filter_buttons(self):
        """更新按钮启用状态"""
        enabled = app_config.filter.enabled
        self.filter_search.setEnabled(enabled)
        self._clear_search_btn.setEnabled(enabled)
        self.select_all_btn.setEnabled(enabled)
        self.deselect_all_btn.setEnabled(enabled)

    def _on_filter_enabled_changed(self, state):
        """过滤开关状态变化"""
        enabled = (state == Qt.CheckState.Checked.value)
        app_config.filter.enabled = enabled
        self._update_filter_buttons()

        # 禁用过滤时，恢复全选所有类别
        if not enabled and hasattr(self, '_class_buttons'):
            for btn in self._class_buttons.values():
                btn.setChecked(True)
                btn.setStyleSheet(self._get_class_button_style(True))
            self._update_filter_count()
            self._sync_filter_config()

    def _on_filter_search_changed(self, text):
        """搜索文本变化"""
        self._search_text = text.lower()
        self._apply_filter_search()

    def _apply_filter_search(self):
        """应用搜索过滤"""
        if not hasattr(self, '_class_buttons'):
            return

        for class_id, btn in self._class_buttons.items():
            class_name = self._class_names[class_id].lower()
            if self._search_text and self._search_text not in class_name:
                btn.hide()
            else:
                btn.show()

    def _on_clear_search(self):
        """清除搜索"""
        self.filter_search.clear()

    def _on_select_all(self):
        """全选"""
        for btn in self._class_buttons.values():
            btn.setChecked(True)
            btn.setStyleSheet(self._get_class_button_style(True))
        self._update_filter_count()
        self._sync_filter_config()

    def _on_deselect_all(self):
        """取消全选"""
        for btn in self._class_buttons.values():
            btn.setChecked(False)
            btn.setStyleSheet(self._get_class_button_style(False))
        self._update_filter_count()
        self._sync_filter_config()

    def _on_class_button_clicked(self, class_id: int, checked: bool):
        """类别按钮点击"""
        btn = self._class_buttons[class_id]
        btn.setStyleSheet(self._get_class_button_style(checked))
        self._update_filter_count()
        self._sync_filter_config()

    def _sync_filter_config(self):
        """同步过滤配置到全局"""
        selected = [cid for cid, btn in self._class_buttons.items() if btn.isChecked()]
        app_config.filter.selected_classes = selected

    def _create_playback_group(self) -> QGroupBox:
        """创建播放控制分组"""
        group = QGroupBox("播放控制")
        layout = QHBoxLayout()

        self.start_btn = QPushButton("开始")
        self.start_btn.setMinimumHeight(40)
        self.start_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                border-radius: 5px;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        self.start_btn.clicked.connect(self._on_start_clicked)

        self.pause_btn = QPushButton("暂停")
        self.pause_btn.setEnabled(False)
        self.pause_btn.setMinimumHeight(40)
        self.pause_btn.setStyleSheet("""
            QPushButton {
                background-color: #FF9800;
                color: white;
                border: none;
                border-radius: 5px;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
            QPushButton:hover {
                background-color: #e68a00;
            }
        """)
        self.pause_btn.clicked.connect(self._on_pause_clicked)

        self.stop_btn = QPushButton("停止")
        self.stop_btn.setEnabled(False)
        self.stop_btn.setMinimumHeight(40)
        self.stop_btn.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
                color: white;
                border: none;
                border-radius: 5px;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
            QPushButton:hover {
                background-color: #d32f2f;
            }
        """)
        self.stop_btn.clicked.connect(self._on_stop_clicked)

        layout.addWidget(self.start_btn)
        layout.addWidget(self.pause_btn)
        layout.addWidget(self.stop_btn)

        group.setLayout(layout)
        return group

    def _on_source_type_changed(self):
        """输入源类型切换"""
        if self.file_radio.isChecked():
            self.file_path_edit.setEnabled(True)
            self.file_browse_btn.setEnabled(True)
            self.stream_url_edit.setEnabled(False)
        else:
            self.file_path_edit.setEnabled(False)
            self.file_browse_btn.setEnabled(False)
            self.stream_url_edit.setEnabled(True)

    def _on_conf_changed(self, value: int):
        """置信度变化"""
        conf = value / 100.0
        self.conf_value_label.setText(f"{conf:.2f}")
        app_config.model.confidence = conf

    def _on_iou_changed(self, value: int):
        """IOU变化"""
        iou = value / 100.0
        self.iou_value_label.setText(f"{iou:.2f}")
        app_config.model.iou_threshold = iou

    def _on_skip_changed(self, value: int):
        """跳帧值变化"""
        self.skip_value_label.setText(str(value))
        if (self.main_window is not None
                and hasattr(self.main_window, 'video_thread')
                and self.main_window.video_thread is not None):
            self.main_window.video_thread.set_skip_frames(value)

    def _on_annotator_changed(self):
        """标注器设置变化"""
        app_config.annotator.show_box = self.show_box_cb.isChecked()
        app_config.annotator.show_label = self.show_label_cb.isChecked()
        app_config.annotator.show_heatmap = self.show_heatmap_cb.isChecked()
        app_config.annotator.show_trace = self.show_trace_cb.isChecked()
        app_config.annotator.show_mask = self.show_mask_cb.isChecked()
        app_config.annotator.show_duration = self.show_duration_cb.isChecked()

    def _on_trace_changed(self, state: int):
        """轨迹线勾选变化 - 自动启用目标跟踪"""
        if state:  # 勾选时
            if not self.enable_tracker_cb.isChecked():
                self.enable_tracker_cb.setChecked(True)
                app_config.tracker.enabled = True
        self._on_annotator_changed()

    def _on_duration_changed(self, state: int):
        """计时器勾选变化 - 自动启用目标跟踪"""
        if state:  # 勾选时
            if not self.enable_tracker_cb.isChecked():
                self.enable_tracker_cb.setChecked(True)
                app_config.tracker.enabled = True
        app_config.annotator.show_duration = bool(state)
        self._on_annotator_changed()

    def _on_thickness_changed(self, value: int):
        """线宽变化"""
        self.thickness_value_label.setText(str(value))
        app_config.annotator.box_thickness = value

    def _on_box_style_changed(self, index: int):
        """检测框样式变化"""
        style_values = [
            "box", "round_box", "corner", "circle",
            "triangle", "ellipse", "percentage_bar"
        ]
        app_config.annotator.box_style = style_values[index]

    def _on_tracker_changed(self):
        """跟踪器启用状态变化"""
        app_config.tracker.enabled = self.enable_tracker_cb.isChecked()

    def _on_tracker_thresh_changed(self, value: int):
        """跟踪阈值变化"""
        thresh = value / 100.0
        self.track_thresh_value.setText(f"{thresh:.2f}")
        app_config.tracker.track_activation_threshold = thresh

    def _on_tracker_buffer_changed(self, value: int):
        """跟踪缓冲变化"""
        self.track_buffer_value.setText(str(value))
        app_config.tracker.lost_track_buffer = value

    def _on_start_clicked(self):
        """开始按钮点击"""
        if self.main_window:
            self.main_window.start_processing()

    def _on_pause_clicked(self):
        """暂停按钮点击"""
        if self.main_window:
            self.main_window.toggle_pause()

    def _on_stop_clicked(self):
        """停止按钮点击"""
        if self.main_window:
            self.main_window.stop_processing()

    def browse_file(self):
        """浏览视频文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频文件",
            "",
            "视频文件 (*.mp4 *.avi *.mov *.mkv);;所有文件 (*)"
        )
        if file_path:
            self.file_path_edit.setText(file_path)

    def browse_model(self):
        """浏览模型文件"""
        model_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型文件",
            "",
            "模型文件 (*.pt *.onnx);;所有文件 (*)"
        )
        if model_path:
            self.model_path_edit.setText(model_path)

    def get_source_info(self) -> tuple:
        """获取输入源信息"""
        if self.file_radio.isChecked():
            return ("file", self.file_path_edit.text())
        else:
            return ("stream", self.stream_url_edit.text())

    def get_model_info(self) -> str:
        """获取模型路径"""
        return self.model_path_edit.text().strip()

    def update_model_status(self, status: str, is_loaded: bool, is_segment: bool = False, class_names: list = None):
        """更新模型状态显示"""
        self.model_info_label.setText(status)
        self.model_info_label.setStyleSheet(
            "color: green;" if is_loaded else "color: gray;"
        )
        self.set_mask_visible(is_segment)
        if is_loaded and class_names:
            self.update_class_filter(class_names)
        else:
            self.update_class_filter([])

    def set_buttons_enabled(self, running: bool, paused: bool = False):
        """设置按钮状态"""
        self.start_btn.setEnabled(not running)
        self.pause_btn.setEnabled(running)
        self.stop_btn.setEnabled(running)

        if running and not paused:
            self.pause_btn.setText("暂停")
        elif paused:
            self.pause_btn.setText("继续")


class VideoPreview(QWidget):
    """视频预览区域"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = None  # 将在设置面板时关联
        self.current_frame = None
        self.scale_x = 1.0
        self.scale_y = 1.0
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)

        # 视频显示标签
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setMouseTracking(True)
        self.video_label.setStyleSheet("""
            QLabel {
                background-color: #1e1e1e;
                border: 1px solid #333;
                color: #666;
                font-size: 16px;
            }
        """)
        self.video_label.setText("\n\n\n等待视频源...\n\n")

        # FPS显示
        self.fps_label = QLabel("FPS: --")
        self.fps_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.fps_label.setStyleSheet("color: #888; font-size: 12px; padding: 5px;")

        # 布局
        layout.addWidget(self.video_label, 1)
        layout.addWidget(self.fps_label)

        self.setLayout(layout)

    def set_main_window(self, main_window):
        """设置主窗口引用"""
        self.main_window = main_window

    def update_frame(self, frame: np.ndarray):
        """更新视频帧"""
        if frame is None or len(frame) == 0:
            return

        # 保存原始帧尺寸
        self.original_height, self.original_width = frame.shape[:2]

        # 计算缩放比例
        label_width = max(self.video_label.width(), 640)
        label_height = max(self.video_label.height(), 480)
        self.scale_x = self.original_width / label_width
        self.scale_y = self.original_height / label_height

        # 调整大小以适应显示区域
        display_frame = resize_frame_to_display(
            frame,
            label_width,
            label_height
        )

        # 转换并显示
        q_image = cv2_to_qimage(display_frame)
        pixmap = QPixmap.fromImage(q_image)
        self.video_label.setPixmap(pixmap)

    def update_fps(self, fps: float):
        """更新FPS显示"""
        self.fps_label.setText(f"FPS: {fps:.1f}")

    def show_placeholder(self):
        """显示占位符"""
        self.video_label.setText("\n\n\n等待视频源...\n\n")
        self.video_label.setPixmap(QPixmap())


class StatsPanel(QWidget):
    """统计信息面板"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)

        title = QLabel("📊 实时统计")
        title.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        title.setStyleSheet("color: #4fc3f7;")
        layout.addWidget(title)

        # 分割线
        line = QLabel("─" * 20)
        line.setStyleSheet("color: #555;")
        layout.addWidget(line)

        # 统计信息
        self.stats_label = QLabel()
        self.stats_label.setWordWrap(True)
        self.stats_label.setStyleSheet("color: #b0b0b0; font-size: 13px; line-height: 1.8;")
        self.stats_label.setText("等待开始处理...")
        layout.addWidget(self.stats_label)

        layout.addStretch()

        self.setLayout(layout)
        self.setMinimumWidth(250)
        self.setStyleSheet("""
            QWidget {
                background-color: #2d2d2d;
                border: 1px solid #444;
                border-radius: 8px;
                padding: 10px;
            }
            QLabel {
                color: #e0e0e0;
            }
        """)

    def update_stats(self, stats: dict):
        """更新统计信息"""
        total = stats.get('total_detections', 0)
        frame_num = stats.get('frame_number', 0)
        fps = stats.get('processing_fps', 0)

        text = f"检测数量: {total}\n"
        text += f"处理帧数: {frame_num}\n"
        text += f"处理FPS: {fps:.1f}"

        # 区域统计
        zone_stats = stats.get('zone_stats', {})
        if zone_stats:
            text += f"\n\n--- 区域统计 ---"
            if zone_stats.get('line_crossing_in'):
                text += f"\n进入: {zone_stats['line_crossing_in']}"
            if zone_stats.get('line_crossing_out'):
                text += f"\n离开: {zone_stats['line_crossing_out']}"
            if zone_stats.get('zone_current'):
                text += f"\n区域内: {zone_stats['zone_current']}"
            if zone_stats.get('zone_total_enter'):
                text += f"\n进入区域: {zone_stats['zone_total_enter']}"
            if zone_stats.get('zone_total_exit'):
                text += f"\n离开区域: {zone_stats['zone_total_exit']}"

        self.stats_label.setText(text)


class MainWindow(QMainWindow):
    """主窗口"""

    def __init__(self):
        super().__init__()
        self.video_thread: Optional[VideoThread] = None
        self.is_processing = False
        self.is_paused = False

        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        self.setWindowTitle("YOLO效果增强工具")
        self.setMinimumSize(1400, 800)

        # 中心部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主布局 - 三列
        main_layout = QHBoxLayout()
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)

        # 左侧：控制面板（固定宽度）
        self.control_panel = ControlPanel(self)
        self.control_panel.setMaximumWidth(350)
        main_layout.addWidget(self.control_panel)

        # 中间：视频预览（自适应宽度）
        self.preview = VideoPreview()
        self.preview.set_main_window(self)
        main_layout.addWidget(self.preview, 1)

        # 右侧：统计面板（固定宽度）
        self.stats_panel = StatsPanel()
        self.stats_panel.setMaximumWidth(280)
        main_layout.addWidget(self.stats_panel)

        central_widget.setLayout(main_layout)

        # 状态栏
        self.statusBar().showMessage("就绪")

    def start_processing(self):
        """开始处理"""
        if self.is_processing:
            return

        # 获取输入源
        source_type, source_path = self.control_panel.get_source_info()

        if not source_path:
            QMessageBox.warning(self, "警告", "请先选择视频文件或输入视频流地址")
            return

        # 获取模型路径
        model_path = self.control_panel.get_model_info()
        if not model_path:
            QMessageBox.warning(self, "警告", "请先选择模型文件")
            return

        # 创建视频线程
        self.video_thread = VideoThread(self)

        # 信号连接
        self.video_thread.frame_ready.connect(self.on_frame_ready)
        self.video_thread.stats_ready.connect(self.on_stats_ready)
        self.video_thread.error_occurred.connect(self.on_error)
        self.video_thread.finished.connect(self.on_finished)

        # 更新按钮状态
        self.control_panel.set_buttons_enabled(True, False)

        # 更新状态栏
        self.statusBar().showMessage(f"正在打开: {source_path}")

        # 打开视频源
        if not self.video_thread.open_source(source_type, source_path):
            QMessageBox.critical(self, "错误", "无法打开视频源")
            self.video_thread = None
            self.control_panel.set_buttons_enabled(False)
            return

        # 加载模型
        self.statusBar().showMessage("正在加载模型...")
        is_segment = self.video_thread.load_model(model_path)
        if not is_segment and self.video_thread.yolo_model.class_names == []:
            QMessageBox.critical(self, "错误", "模型加载失败")
            self.video_thread.stop()
            self.video_thread = None
            self.control_panel.set_buttons_enabled(False)
            return

        # 更新模型状态
        class_names = self.video_thread.yolo_model.get_class_names()
        class_count = len(class_names)
        seg_label = "-seg" if is_segment else ""
        self.control_panel.update_model_status(
            f"已加载{seg_label} ({class_count} 类)",
            True,
            is_segment,
            class_names
        )

        # 应用当前配置
        self.video_thread.update_config()

        # 启动线程
        self.video_thread.start()

        self.is_processing = True
        self.is_paused = False
        self.statusBar().showMessage("处理中...")

    def toggle_pause(self):
        """切换暂停/继续"""
        if not self.video_thread:
            return

        if self.is_paused:
            self.video_thread.resume()
            self.is_paused = False
            self.control_panel.set_buttons_enabled(True, False)
            self.statusBar().showMessage("处理中...")
        else:
            self.video_thread.pause()
            self.is_paused = True
            self.control_panel.set_buttons_enabled(True, True)
            self.statusBar().showMessage("已暂停")

    def stop_processing(self):
        """停止处理"""
        if self.video_thread:
            self.video_thread.stop()
            if self.video_thread.isRunning():
                self.video_thread.wait(3000)
                if self.video_thread.isRunning():
                    self.video_thread.terminate()
            self.video_thread = None

        self.is_processing = False
        self.is_paused = False
        self.control_panel.set_buttons_enabled(False)
        self.control_panel.update_model_status("模型未加载", False)
        self.preview.show_placeholder()
        self.statusBar().showMessage("已停止")

    def on_frame_ready(self, frame: np.ndarray):
        """处理帧准备好"""
        self.preview.update_frame(frame)

    def on_stats_ready(self, stats: dict):
        """统计信息准备好"""
        self.stats_panel.update_stats(stats)
        if 'processing_fps' in stats:
            self.preview.update_fps(stats['processing_fps'])

    def on_error(self, error_msg: str):
        """发生错误"""
        QMessageBox.critical(self, "错误", error_msg)

    def on_finished(self):
        """处理完成"""
        self.is_processing = False
        self.is_paused = False
        self.control_panel.set_buttons_enabled(False)
        self.statusBar().showMessage("处理完成")

    def closeEvent(self, event):
        """窗口关闭事件"""
        self.stop_processing()
        event.accept()


def main():
    """主函数"""
    app = QApplication(sys.argv)

    # 设置中文字体
    font = QFont("Microsoft YaHei", 9)
    app.setFont(font)

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
