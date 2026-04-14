# -*- coding: utf-8 -*-
"""
视频处理模块 - 负责视频/流的读取和控制
"""

import cv2
import numpy as np
from typing import Optional, Generator, Tuple
import logging

logger = logging.getLogger(__name__)


class VideoSource:
    """视频源管理类"""

    def __init__(self):
        self.cap: Optional[cv2.VideoCapture] = None
        self.source_type: str = "file"  # file 或 stream
        self.source_path: str = ""
        self.fps: float = 0.0
        self.frame_count: int = 0
        self.width: int = 0
        self.height: int = 0
        self.is_opened: bool = False
        self._reconnect_attempts: int = 0
        self._max_reconnect: int = 5

    def open_file(self, file_path: str) -> bool:
        """
        打开视频文件

        Args:
            file_path: 视频文件路径

        Returns:
            是否成功打开
        """
        self.close()
        self.source_type = "file"
        self.source_path = file_path
        self.cap = cv2.VideoCapture(file_path)

        if not self.cap.isOpened():
            logger.error(f"无法打开视频文件: {file_path}")
            return False

        self._update_video_info()
        self.is_opened = True
        logger.info(f"成功打开视频文件: {file_path}")
        return True

    def open_stream(self, stream_url: str) -> bool:
        """
        打开视频流

        Args:
            stream_url: 视频流地址 (RTSP/HTTP)

        Returns:
            是否成功打开
        """
        self.close()
        self.source_type = "stream"
        self.source_path = stream_url
        self.cap = cv2.VideoCapture(stream_url)

        if not self.cap.isOpened():
            logger.error(f"无法打开视频流: {stream_url}")
            return False

        self._update_video_info()
        self.is_opened = True
        self._reconnect_attempts = 0
        logger.info(f"成功打开视频流: {stream_url}")
        return True

    def _update_video_info(self):
        """更新视频信息"""
        if self.cap:
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        读取一帧

        Returns:
            (是否成功, 帧数据)
        """
        if not self.cap or not self.is_opened:
            return False, None

        ret, frame = self.cap.read()

        if not ret:
            if self.source_type == "stream":
                # 视频流断开，尝试重连
                return self._reconnect()
            else:
                # 视频文件播放结束
                return False, None

        self._reconnect_attempts = 0
        return True, frame

    def _reconnect(self) -> Tuple[bool, Optional[np.ndarray]]:
        """尝试重连视频流"""
        self._reconnect_attempts += 1

        if self._reconnect_attempts > self._max_reconnect:
            logger.error("视频流重连失败")
            return False, None

        logger.warning(f"视频流断开，尝试重连 ({self._reconnect_attempts}/{self._max_reconnect})")
        self.cap.release()
        self.cap = cv2.VideoCapture(self.source_path)

        if self.cap.isOpened():
            return self.read_frame()

        return False, None

    def grab_frame(self, skip_frames: int = 1) -> Tuple[bool, Optional[np.ndarray]]:
        """
        跳帧读取

        Args:
            skip_frames: 跳过的帧数

        Returns:
            (是否成功, 帧数据)
        """
        for _ in range(skip_frames):
            if not self.cap or not self.cap.grab():
                return False, None
        return self.read_frame()

    def seek(self, frame_number: int) -> bool:
        """
        跳转到指定帧

        Args:
            frame_number: 目标帧号

        Returns:
            是否成功
        """
        if self.source_type == "stream":
            logger.warning("视频流不支持 seek 操作")
            return False

        if not self.cap:
            return False

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        return True

    def restart(self) -> bool:
        """从头开始播放"""
        return self.seek(0)

    def get_position(self) -> int:
        """获取当前帧位置"""
        if self.cap:
            return int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        return 0

    def close(self):
        """关闭视频源"""
        if self.cap:
            self.cap.release()
            self.cap = None
        self.is_opened = False

    def __del__(self):
        self.close()


class FrameGenerator:
    """帧生成器，用于批量获取帧"""

    def __init__(self, video_source: VideoSource, skip_frames: int = 1):
        self.video_source = video_source
        self.skip_frames = skip_frames
        self.frame_index: int = 0

    def __iter__(self) -> Generator[Tuple[int, np.ndarray], None, None]:
        """迭代获取帧"""
        while True:
            ret, frame = self.video_source.grab_frame(self.skip_frames)

            if not ret:
                break

            yield self.frame_index, frame
            self.frame_index += 1

    def reset(self):
        """重置迭代器"""
        self.frame_index = 0
        self.video_source.restart()
