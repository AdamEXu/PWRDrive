from ..util import vector_pb2 as _vector_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class PointCloud2d(_message.Message):
    __slots__ = ("lidar_id", "ranges")
    LIDAR_ID_FIELD_NUMBER: _ClassVar[int]
    RANGES_FIELD_NUMBER: _ClassVar[int]
    lidar_id: str
    ranges: _containers.RepeatedCompositeFieldContainer[_vector_pb2.Vector2]
    def __init__(self, lidar_id: _Optional[str] = ..., ranges: _Optional[_Iterable[_Union[_vector_pb2.Vector2, _Mapping]]] = ...) -> None: ...

class PointCloud3d(_message.Message):
    __slots__ = ("lidar_id", "ranges")
    LIDAR_ID_FIELD_NUMBER: _ClassVar[int]
    RANGES_FIELD_NUMBER: _ClassVar[int]
    lidar_id: str
    ranges: _containers.RepeatedCompositeFieldContainer[_vector_pb2.Vector3]
    def __init__(self, lidar_id: _Optional[str] = ..., ranges: _Optional[_Iterable[_Union[_vector_pb2.Vector3, _Mapping]]] = ...) -> None: ...

class Health(_message.Message):
    __slots__ = ("status", "message")
    STATUS_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    status: int
    message: str
    def __init__(self, status: _Optional[int] = ..., message: _Optional[str] = ...) -> None: ...

class LidarData(_message.Message):
    __slots__ = ("point_cloud_2d", "point_cloud_3d", "health")
    POINT_CLOUD_2D_FIELD_NUMBER: _ClassVar[int]
    POINT_CLOUD_3D_FIELD_NUMBER: _ClassVar[int]
    HEALTH_FIELD_NUMBER: _ClassVar[int]
    point_cloud_2d: PointCloud2d
    point_cloud_3d: PointCloud3d
    health: Health
    def __init__(self, point_cloud_2d: _Optional[_Union[PointCloud2d, _Mapping]] = ..., point_cloud_3d: _Optional[_Union[PointCloud3d, _Mapping]] = ..., health: _Optional[_Union[Health, _Mapping]] = ...) -> None: ...
