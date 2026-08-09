from ..util import position_pb2 as _position_pb2
from ..util import vector_pb2 as _vector_pb2
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class OdometryData(_message.Message):
    __slots__ = ("position", "velocity", "position_change", "time_change_s", "omega")
    POSITION_FIELD_NUMBER: _ClassVar[int]
    VELOCITY_FIELD_NUMBER: _ClassVar[int]
    POSITION_CHANGE_FIELD_NUMBER: _ClassVar[int]
    TIME_CHANGE_S_FIELD_NUMBER: _ClassVar[int]
    OMEGA_FIELD_NUMBER: _ClassVar[int]
    position: _position_pb2.Position2d
    velocity: _vector_pb2.Vector2
    position_change: _vector_pb2.Vector2
    time_change_s: float
    omega: float
    def __init__(self, position: _Optional[_Union[_position_pb2.Position2d, _Mapping]] = ..., velocity: _Optional[_Union[_vector_pb2.Vector2, _Mapping]] = ..., position_change: _Optional[_Union[_vector_pb2.Vector2, _Mapping]] = ..., time_change_s: _Optional[float] = ..., omega: _Optional[float] = ...) -> None: ...
