from ..util import vector_pb2 as _vector_pb2
from ..util import position_pb2 as _position_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class AprilTagData(_message.Message):
    __slots__ = ("world_tags", "raw_tags")
    WORLD_TAGS_FIELD_NUMBER: _ClassVar[int]
    RAW_TAGS_FIELD_NUMBER: _ClassVar[int]
    world_tags: WorldTags
    raw_tags: RawTags
    def __init__(self, world_tags: _Optional[_Union[WorldTags, _Mapping]] = ..., raw_tags: _Optional[_Union[RawTags, _Mapping]] = ...) -> None: ...

class WorldTags(_message.Message):
    __slots__ = ("tags",)
    TAGS_FIELD_NUMBER: _ClassVar[int]
    tags: _containers.RepeatedCompositeFieldContainer[ProcessedTag]
    def __init__(self, tags: _Optional[_Iterable[_Union[ProcessedTag, _Mapping]]] = ...) -> None: ...

class RawTags(_message.Message):
    __slots__ = ("corners",)
    CORNERS_FIELD_NUMBER: _ClassVar[int]
    corners: _containers.RepeatedCompositeFieldContainer[UnprocessedTag]
    def __init__(self, corners: _Optional[_Iterable[_Union[UnprocessedTag, _Mapping]]] = ...) -> None: ...

class ProcessedTag(_message.Message):
    __slots__ = ("id", "pose_R", "pose_t", "positionWPILib", "rotationWPILib", "confidence")
    ID_FIELD_NUMBER: _ClassVar[int]
    POSE_R_FIELD_NUMBER: _ClassVar[int]
    POSE_T_FIELD_NUMBER: _ClassVar[int]
    POSITIONWPILIB_FIELD_NUMBER: _ClassVar[int]
    ROTATIONWPILIB_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    id: int
    pose_R: _containers.RepeatedScalarFieldContainer[float]
    pose_t: _containers.RepeatedScalarFieldContainer[float]
    positionWPILib: _vector_pb2.Vector3
    rotationWPILib: _position_pb2.Rotation3d
    confidence: float
    def __init__(self, id: _Optional[int] = ..., pose_R: _Optional[_Iterable[float]] = ..., pose_t: _Optional[_Iterable[float]] = ..., positionWPILib: _Optional[_Union[_vector_pb2.Vector3, _Mapping]] = ..., rotationWPILib: _Optional[_Union[_position_pb2.Rotation3d, _Mapping]] = ..., confidence: _Optional[float] = ...) -> None: ...

class UnprocessedTag(_message.Message):
    __slots__ = ("id", "corners", "confidence")
    ID_FIELD_NUMBER: _ClassVar[int]
    CORNERS_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    id: int
    corners: _containers.RepeatedCompositeFieldContainer[_vector_pb2.Vector2]
    confidence: float
    def __init__(self, id: _Optional[int] = ..., corners: _Optional[_Iterable[_Union[_vector_pb2.Vector2, _Mapping]]] = ..., confidence: _Optional[float] = ...) -> None: ...
