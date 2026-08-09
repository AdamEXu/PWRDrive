from ..util import vector_pb2 as _vector_pb2
from ..util import position_pb2 as _position_pb2
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class ImuData(_message.Message):
    __slots__ = ("position", "velocity", "acceleration", "angularVelocityXYZ")
    POSITION_FIELD_NUMBER: _ClassVar[int]
    VELOCITY_FIELD_NUMBER: _ClassVar[int]
    ACCELERATION_FIELD_NUMBER: _ClassVar[int]
    ANGULARVELOCITYXYZ_FIELD_NUMBER: _ClassVar[int]
    position: _position_pb2.Position3d
    velocity: _vector_pb2.Vector3
    acceleration: _vector_pb2.Vector3
    angularVelocityXYZ: _vector_pb2.Vector3
    def __init__(self, position: _Optional[_Union[_position_pb2.Position3d, _Mapping]] = ..., velocity: _Optional[_Union[_vector_pb2.Vector3, _Mapping]] = ..., acceleration: _Optional[_Union[_vector_pb2.Vector3, _Mapping]] = ..., angularVelocityXYZ: _Optional[_Union[_vector_pb2.Vector3, _Mapping]] = ...) -> None: ...
