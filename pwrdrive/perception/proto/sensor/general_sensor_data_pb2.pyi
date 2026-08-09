from ..sensor import apriltags_pb2 as _apriltags_pb2
from ..sensor import odometry_pb2 as _odometry_pb2
from ..sensor import camera_sensor_pb2 as _camera_sensor_pb2
from ..sensor import imu_pb2 as _imu_pb2
from ..sensor import lidar_pb2 as _lidar_pb2
from ..sensor import inference_pb2 as _inference_pb2
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class SensorName(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    APRIL_TAGS: _ClassVar[SensorName]
    ODOMETRY: _ClassVar[SensorName]
    IMU: _ClassVar[SensorName]
    LIDAR: _ClassVar[SensorName]
    CAMERA: _ClassVar[SensorName]
    INFERENCE: _ClassVar[SensorName]
APRIL_TAGS: SensorName
ODOMETRY: SensorName
IMU: SensorName
LIDAR: SensorName
CAMERA: SensorName
INFERENCE: SensorName

class GeneralSensorData(_message.Message):
    __slots__ = ("sensor_name", "sensor_id", "timestamp", "processing_time_ms", "apriltags", "odometry", "image", "lidar", "imu", "inference")
    SENSOR_NAME_FIELD_NUMBER: _ClassVar[int]
    SENSOR_ID_FIELD_NUMBER: _ClassVar[int]
    TIMESTAMP_FIELD_NUMBER: _ClassVar[int]
    PROCESSING_TIME_MS_FIELD_NUMBER: _ClassVar[int]
    APRILTAGS_FIELD_NUMBER: _ClassVar[int]
    ODOMETRY_FIELD_NUMBER: _ClassVar[int]
    IMAGE_FIELD_NUMBER: _ClassVar[int]
    LIDAR_FIELD_NUMBER: _ClassVar[int]
    IMU_FIELD_NUMBER: _ClassVar[int]
    INFERENCE_FIELD_NUMBER: _ClassVar[int]
    sensor_name: SensorName
    sensor_id: str
    timestamp: int
    processing_time_ms: int
    apriltags: _apriltags_pb2.AprilTagData
    odometry: _odometry_pb2.OdometryData
    image: _camera_sensor_pb2.ImageData
    lidar: _lidar_pb2.LidarData
    imu: _imu_pb2.ImuData
    inference: _inference_pb2.InferenceData
    def __init__(self, sensor_name: _Optional[_Union[SensorName, str]] = ..., sensor_id: _Optional[str] = ..., timestamp: _Optional[int] = ..., processing_time_ms: _Optional[int] = ..., apriltags: _Optional[_Union[_apriltags_pb2.AprilTagData, _Mapping]] = ..., odometry: _Optional[_Union[_odometry_pb2.OdometryData, _Mapping]] = ..., image: _Optional[_Union[_camera_sensor_pb2.ImageData, _Mapping]] = ..., lidar: _Optional[_Union[_lidar_pb2.LidarData, _Mapping]] = ..., imu: _Optional[_Union[_imu_pb2.ImuData, _Mapping]] = ..., inference: _Optional[_Union[_inference_pb2.InferenceData, _Mapping]] = ...) -> None: ...
