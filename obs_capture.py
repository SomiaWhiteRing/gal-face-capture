from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import obsws_python as obs


@dataclass(slots=True)
class ObsConnectionConfig:
    host: str = "127.0.0.1"
    port: int = 4455
    password: str = ""
    timeout_seconds: float = 3.0


class ObsProgramCapture:
    def __init__(self, config: ObsConnectionConfig) -> None:
        self._config = config
        self._client: obs.ReqClient | None = None

    def close(self) -> None:
        if self._client is None:
            return
        self._client.disconnect()
        self._client = None

    def capture_program_frame(
        self,
        *,
        image_format: str = "png",
        width: int | None = None,
        height: int | None = None,
        quality: int = -1,
    ) -> tuple[str, np.ndarray]:
        response = self._request_program_frame(
            image_format=image_format,
            width=width,
            height=height,
            quality=quality,
        )
        scene_name = response[0]
        image = decode_obs_image_data(response[1])
        return scene_name, image

    def capture_preview_frame(self) -> tuple[str, np.ndarray]:
        return self.capture_program_frame(
            image_format="jpg",
            width=1280,
            height=720,
            quality=80,
        )

    def _request_program_frame(
        self,
        *,
        image_format: str,
        width: int | None,
        height: int | None,
        quality: int,
    ) -> tuple[str, str]:
        last_error: Exception | None = None
        for attempt in range(2):
            client = self._ensure_client(reset=attempt > 0)
            try:
                scene_name = client.get_current_program_scene().current_program_scene_name
                screenshot = client.get_source_screenshot(
                    scene_name,
                    image_format,
                    width,
                    height,
                    quality,
                )
                return scene_name, screenshot.image_data
            except Exception as error:
                last_error = error
                self.close()
        assert last_error is not None
        raise last_error

    def _ensure_client(self, *, reset: bool = False) -> obs.ReqClient:
        if reset:
            self.close()
        if self._client is None:
            self._client = obs.ReqClient(
                host=self._config.host,
                port=self._config.port,
                password=self._config.password,
                timeout=self._config.timeout_seconds,
            )
        return self._client


def decode_obs_image_data(image_data: str) -> np.ndarray:
    if "," in image_data:
        _, encoded = image_data.split(",", 1)
    else:
        encoded = image_data

    buffer = base64.b64decode(encoded)
    image = cv2.imdecode(np.frombuffer(buffer, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("OBS returned image data that OpenCV could not decode")
    return image
