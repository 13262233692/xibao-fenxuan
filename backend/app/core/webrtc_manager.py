from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Dict, Optional

from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame
import numpy as np

logger = logging.getLogger(__name__)


class VisionVideoTrack(VideoStreamTrack):
    """
    A video track that receives frames from the frontend WebRTC stream,
    processes them through the dead cell detector, and re-transmits
    annotated frames back to the frontend.
    """

    def __init__(self):
        super().__init__()
        self._latest_frame: Optional[np.ndarray] = None
        self._annotated_frame: Optional[np.ndarray] = None
        self._frame_lock = asyncio.Lock()
        self._frame_count = 0
        self._detection_callback = None
        self._width = 640
        self._height = 480

    def set_detection_callback(self, callback):
        self._detection_callback = callback

    def update_frame(self, frame: np.ndarray):
        self._latest_frame = frame.copy()
        self._frame_count += 1

    def set_annotated_frame(self, frame: np.ndarray):
        self._annotated_frame = frame.copy()

    async def recv(self) -> VideoFrame:
        pts, time_base = await self.next_timestamp()

        async with self._frame_lock:
            if self._annotated_frame is not None:
                frame_data = self._annotated_frame
            elif self._latest_frame is not None:
                frame_data = self._latest_frame
            else:
                frame_data = np.zeros(
                    (self._height, self._width, 3), dtype=np.uint8
                )

        if len(frame_data.shape) == 2:
            frame_data = cv2.cvtColor(frame_data, cv2.COLOR_GRAY2BGR)
        elif frame_data.shape[2] == 4:
            frame_data = frame_data[:, :, :3]

        frame = VideoFrame.from_ndarray(frame_data, format="bgr24")
        frame.pts = pts
        frame.time_base = time_base

        if self._detection_callback and self._latest_frame is not None:
            try:
                asyncio.get_event_loop().run_in_executor(
                    None, self._detection_callback, self._latest_frame, self._frame_count
                )
            except Exception as e:
                logger.error(f"Detection callback error: {e}")

        return frame


try:
    import cv2
except ImportError:
    cv2 = None


class WebRTCManager:
    """
    Manages WebRTC peer connections for video streaming between
    the Vue frontend (camera/microscope) and the backend (vision processing).

    Signaling flow:
    1. Frontend creates RTCPeerConnection, adds video track, creates offer
    2. Frontend sends SDP offer to POST /api/v1/webrtc/offer
    3. Backend creates RTCPeerConnection with VisionVideoTrack, sets remote description
    4. Backend creates answer, returns SDP answer
    5. Frontend sets remote description → video flows bidirectionally
    """

    def __init__(self):
        self._connections: Dict[str, RTCPeerConnection] = {}
        self._video_tracks: Dict[str, VisionVideoTrack] = {}
        self._detection_callback = None

    def set_detection_callback(self, callback):
        self._detection_callback = callback

    async def handle_offer(
        self,
        sdp: str,
        type_: str = "offer",
    ) -> Dict[str, str]:
        connection_id = str(uuid.uuid4())

        pc = RTCPeerConnection()

        video_track = VisionVideoTrack()
        if self._detection_callback:
            video_track.set_detection_callback(self._detection_callback)

        pc.addTrack(video_track)

        self._connections[connection_id] = pc
        self._video_tracks[connection_id] = video_track

        @pc.on("connectionstatechange")
        async def on_state():
            logger.info(f"WebRTC {connection_id}: state={pc.connectionState}")
            if pc.connectionState in ("failed", "closed"):
                await self._cleanup(connection_id)

        @pc.on("track")
        def on_track(track):
            logger.info(f"WebRTC {connection_id}: received track kind={track.kind}")
            if track.kind == "video":
                asyncio.ensure_future(self._receive_video(track, video_track))

        offer = RTCSessionDescription(sdp=sdp, type=type_)
        await pc.setRemoteDescription(offer)

        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return {
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
            "connection_id": connection_id,
        }

    async def _receive_video(self, track, output_track: VisionVideoTrack):
        """
        Continuously receive video frames from the frontend track
        and forward them to the vision processing pipeline.
        """
        try:
            while True:
                frame = await track.recv()
                img = frame.to_ndarray(format="bgr24")
                output_track.update_frame(img)
        except Exception as e:
            logger.info(f"Video track ended: {e}")

    async def update_annotated_frame(self, connection_id: str, frame: np.ndarray):
        track = self._video_tracks.get(connection_id)
        if track:
            track.set_annotated_frame(frame)

    def get_video_track(self, connection_id: str) -> Optional[VisionVideoTrack]:
        return self._video_tracks.get(connection_id)

    async def close_connection(self, connection_id: str):
        await self._cleanup(connection_id)

    async def _cleanup(self, connection_id: str):
        pc = self._connections.pop(connection_id, None)
        self._video_tracks.pop(connection_id, None)
        if pc:
            await pc.close()

    async def close_all(self):
        for cid in list(self._connections.keys()):
            await self._cleanup(cid)


_webrtc_manager: Optional[WebRTCManager] = None


def get_webrtc_manager() -> WebRTCManager:
    global _webrtc_manager
    if _webrtc_manager is None:
        _webrtc_manager = WebRTCManager()
    return _webrtc_manager
