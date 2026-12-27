#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
import time
from functools import cached_property

from lerobot.types import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

try:
    import setaur as _setaur
    from setaur import SourceType as _SourceType

    _SETAUR_AVAILABLE = True
except ImportError:
    _SETAUR_AVAILABLE = False

from ..omx_follower import OmxFollower
from ..omx_follower.config_omx_follower import OmxFollowerConfig
from ..robot import Robot
from .config_bi_omx_follower import BiOmxFollowerConfig

logger = logging.getLogger(__name__)

_LEFT_ARM_ENCODER_SENSORS = [
    ("shoulder_pan.pos",  "OLL0"),
    ("shoulder_lift.pos", "OLL1"),
    ("elbow_flex.pos",    "OLL2"),
    ("wrist_flex.pos",    "OLL3"),
    ("wrist_roll.pos",    "OLL4"),
    ("gripper.pos",       "OLL5"),
]


class BiOmxFollower(Robot):
    """
    Bimanual [OMX](https://github.com/ROBOTIS-GIT/open_manipulator) follower robot,
    composed of two OmxFollower arms controlled as a single robot.
    """

    config_class = BiOmxFollowerConfig
    name = "bi_omx_follower"

    def __init__(self, config: BiOmxFollowerConfig):
        super().__init__(config)
        self.config = config

        left_arm_config = OmxFollowerConfig(
            id=f"{config.id}_left" if config.id else None,
            calibration_dir=config.calibration_dir,
            port=config.left_arm_config.port,
            disable_torque_on_disconnect=config.left_arm_config.disable_torque_on_disconnect,
            max_relative_target=config.left_arm_config.max_relative_target,
            cameras=config.left_arm_config.cameras,
            use_degrees=config.left_arm_config.use_degrees,
        )

        right_arm_config = OmxFollowerConfig(
            id=f"{config.id}_right" if config.id else None,
            calibration_dir=config.calibration_dir,
            port=config.right_arm_config.port,
            disable_torque_on_disconnect=config.right_arm_config.disable_torque_on_disconnect,
            max_relative_target=config.right_arm_config.max_relative_target,
            cameras=config.right_arm_config.cameras,
            use_degrees=config.right_arm_config.use_degrees,
        )

        self.left_arm = OmxFollower(left_arm_config)
        self.right_arm = OmxFollower(right_arm_config)

        # Only for compatibility with other parts of the codebase that expect a `robot.cameras` attribute
        self.cameras = {**self.left_arm.cameras, **self.right_arm.cameras}

    @property
    def _motors_ft(self) -> dict[str, type]:
        left_arm_motors_ft = self.left_arm._motors_ft
        right_arm_motors_ft = self.right_arm._motors_ft

        return {
            **{f"left_{k}": v for k, v in left_arm_motors_ft.items()},
            **{f"right_{k}": v for k, v in right_arm_motors_ft.items()},
        }

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        left_arm_cameras_ft = self.left_arm._cameras_ft
        right_arm_cameras_ft = self.right_arm._cameras_ft

        return {
            **{f"left_{k}": v for k, v in left_arm_cameras_ft.items()},
            **{f"right_{k}": v for k, v in right_arm_cameras_ft.items()},
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    @property
    def is_connected(self) -> bool:
        return self.left_arm.is_connected and self.right_arm.is_connected

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self.left_arm.connect(calibrate)
        self.right_arm.connect(calibrate)

        robot_key = os.getenv("SETAUR_ROBOT_KEY")
        if _SETAUR_AVAILABLE and robot_key:
            creds_file = os.getenv("SETAUR_CREDS_FILE") or None
            _setaur.init(robot_key, creds_file=creds_file)
            self._setaur_enabled = True
            logger.info("Setaur encoder telemetry enabled (left arm: OLL0–OLL5)")

            camera_sensor_id = os.getenv("SETAUR_CAMERA_SENSOR_ID")
            if camera_sensor_id:
                try:
                    import cv2 as _cv2  # noqa: PLC0415

                    cam_device = os.getenv("SETAUR_CAMERA_DEVICE", "/dev/cam_top")
                    cap = _cv2.VideoCapture(cam_device)
                    if cap.isOpened():
                        self._setaur_cap = cap
                        self._setaur_cv2 = _cv2
                        self._setaur_frame_id = 0
                        self._setaur_last_frame_ns = 0
                        self._setaur_cam_interval_ns = int(1e9 / 5)  # 5 fps
                        logger.info("Setaur camera telemetry enabled (%s → %s)", cam_device, camera_sensor_id)
                    else:
                        logger.warning("Setaur: could not open camera at %s", cam_device)
                        self._setaur_cap = None
                except ImportError:
                    logger.warning("Setaur: cv2 not available, camera telemetry disabled")
                    self._setaur_cap = None
            else:
                self._setaur_cap = None
        else:
            self._setaur_enabled = False
            self._setaur_cap = None

    @property
    def is_calibrated(self) -> bool:
        return self.left_arm.is_calibrated and self.right_arm.is_calibrated

    def calibrate(self) -> None:
        self.left_arm.calibrate()
        self.right_arm.calibrate()

    def configure(self) -> None:
        self.left_arm.configure()
        self.right_arm.configure()

    def setup_motors(self) -> None:
        self.left_arm.setup_motors()
        self.right_arm.setup_motors()

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        obs_dict = {}

        # Add "left_" prefix
        left_obs = self.left_arm.get_observation()
        timestamp_ns = time.time_ns()
        obs_dict.update({f"left_{key}": value for key, value in left_obs.items()})

        # Add "right_" prefix
        right_obs = self.right_arm.get_observation()
        obs_dict.update({f"right_{key}": value for key, value in right_obs.items()})

        if self._setaur_enabled:
            for motor_key, sensor_id in _LEFT_ARM_ENCODER_SENSORS:
                _setaur.sensor(
                    source_id=sensor_id,
                    source_type=_SourceType.SENSOR,
                    timestamp_ns=timestamp_ns,
                    data={"angle": float(left_obs[motor_key])},
                )

            if self._setaur_cap is not None:
                now_ns = time.time_ns()
                if now_ns - self._setaur_last_frame_ns >= self._setaur_cam_interval_ns:
                    ret, frame = self._setaur_cap.read()
                    if ret:
                        cam_ts_ns = time.time_ns()
                        ok, jpeg_buf = self._setaur_cv2.imencode(
                            ".jpg", frame, [self._setaur_cv2.IMWRITE_JPEG_QUALITY, 80]
                        )
                        if ok:
                            h, w = frame.shape[:2]
                            _setaur.sensor(
                                source_id=os.getenv("SETAUR_CAMERA_SENSOR_ID", "OLL-top"),
                                source_type=_SourceType.SENSOR,
                                timestamp_ns=cam_ts_ns,
                                data={
                                    "timestamp_ns": cam_ts_ns,
                                    "frame_id": self._setaur_frame_id,
                                    "width": w,
                                    "height": h,
                                    "encoding": "jpeg",
                                    "frame_data": jpeg_buf.tobytes(),
                                },
                            )
                            self._setaur_frame_id += 1
                    self._setaur_last_frame_ns = now_ns

        return obs_dict

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        # Remove "left_" prefix
        left_action = {
            key.removeprefix("left_"): value for key, value in action.items() if key.startswith("left_")
        }
        # Remove "right_" prefix
        right_action = {
            key.removeprefix("right_"): value for key, value in action.items() if key.startswith("right_")
        }

        sent_action_left = self.left_arm.send_action(left_action)
        sent_action_right = self.right_arm.send_action(right_action)

        # Add prefixes back
        prefixed_sent_action_left = {f"left_{key}": value for key, value in sent_action_left.items()}
        prefixed_sent_action_right = {f"right_{key}": value for key, value in sent_action_right.items()}

        return {**prefixed_sent_action_left, **prefixed_sent_action_right}

    @check_if_not_connected
    def disconnect(self):
        if self._setaur_enabled:
            if self._setaur_cap is not None:
                self._setaur_cap.release()
                self._setaur_cap = None
            _setaur.shutdown()
            self._setaur_enabled = False

        self.left_arm.disconnect()
        self.right_arm.disconnect()
