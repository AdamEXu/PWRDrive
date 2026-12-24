from ..util import vector_pb2 as _vector_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Position3d(_message.Message):
    __slots__ = ("position", "direction", "velocity")
    POSITION_FIELD_NUMBER: _ClassVar[int]
    DIRECTION_FIELD_NUMBER: _ClassVar[int]
    VELOCITY_FIELD_NUMBER: _ClassVar[int]
    position: _vector_pb2.Vector3
    direction: _vector_pb2.Vector3
    velocity: _vector_pb2.Vector3
    def __init__(self, position: _Optional[_Union[_vector_pb2.Vector3, _Mapping]] = ..., direction: _Optional[_Union[_vector_pb2.Vector3, _Mapping]] = ..., velocity: _Optional[_Union[_vector_pb2.Vector3, _Mapping]] = ...) -> None: ...

class Position2d(_message.Message):
    __slots__ = ("position", "direction", "velocity", "rotation_speed_rad_s")
    POSITION_FIELD_NUMBER: _ClassVar[int]
    DIRECTION_FIELD_NUMBER: _ClassVar[int]
    VELOCITY_FIELD_NUMBER: _ClassVar[int]
    ROTATION_SPEED_RAD_S_FIELD_NUMBER: _ClassVar[int]
    position: _vector_pb2.Vector2
    direction: _vector_pb2.Vector2
    velocity: _vector_pb2.Vector2
    rotation_speed_rad_s: float
    def __init__(self, position: _Optional[_Union[_vector_pb2.Vector2, _Mapping]] = ..., direction: _Optional[_Union[_vector_pb2.Vector2, _Mapping]] = ..., velocity: _Optional[_Union[_vector_pb2.Vector2, _Mapping]] = ..., rotation_speed_rad_s: _Optional[float] = ...) -> None: ...

class Rotation3d(_message.Message):
    __slots__ = ("directionX", "directionY", "directionZ", "yaw", "angular_vel_pitch_rad_s", "angular_vel_yaw_rad_s", "angular_vel_roll_rad_s")
    DIRECTIONX_FIELD_NUMBER: _ClassVar[int]
    DIRECTIONY_FIELD_NUMBER: _ClassVar[int]
    DIRECTIONZ_FIELD_NUMBER: _ClassVar[int]
    YAW_FIELD_NUMBER: _ClassVar[int]
    ANGULAR_VEL_PITCH_RAD_S_FIELD_NUMBER: _ClassVar[int]
    ANGULAR_VEL_YAW_RAD_S_FIELD_NUMBER: _ClassVar[int]
    ANGULAR_VEL_ROLL_RAD_S_FIELD_NUMBER: _ClassVar[int]
    directionX: _vector_pb2.Vector3
    directionY: _vector_pb2.Vector3
    directionZ: _vector_pb2.Vector3
    yaw: float
    angular_vel_pitch_rad_s: float
    angular_vel_yaw_rad_s: float
    angular_vel_roll_rad_s: float
    def __init__(self, directionX: _Optional[_Union[_vector_pb2.Vector3, _Mapping]] = ..., directionY: _Optional[_Union[_vector_pb2.Vector3, _Mapping]] = ..., directionZ: _Optional[_Union[_vector_pb2.Vector3, _Mapping]] = ..., yaw: _Optional[float] = ..., angular_vel_pitch_rad_s: _Optional[float] = ..., angular_vel_yaw_rad_s: _Optional[float] = ..., angular_vel_roll_rad_s: _Optional[float] = ...) -> None: ...

class RobotPosition(_message.Message):
    __slots__ = ("position_2d", "position_3d", "timestamp", "confidence", "P")
    POSITION_2D_FIELD_NUMBER: _ClassVar[int]
    POSITION_3D_FIELD_NUMBER: _ClassVar[int]
    TIMESTAMP_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    P_FIELD_NUMBER: _ClassVar[int]
    position_2d: Position2d
    position_3d: Position3d
    timestamp: float
    confidence: float
    P: _containers.RepeatedScalarFieldContainer[float]
    def __init__(self, position_2d: _Optional[_Union[Position2d, _Mapping]] = ..., position_3d: _Optional[_Union[Position3d, _Mapping]] = ..., timestamp: _Optional[float] = ..., confidence: _Optional[float] = ..., P: _Optional[_Iterable[float]] = ...) -> None: ...
