from ..util import vector_pb2 as _vector_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class InferenceData(_message.Message):
    __slots__ = ("raw_inferences",)
    RAW_INFERENCES_FIELD_NUMBER: _ClassVar[int]
    raw_inferences: RawInferences
    def __init__(self, raw_inferences: _Optional[_Union[RawInferences, _Mapping]] = ...) -> None: ...

class RawInferences(_message.Message):
    __slots__ = ("inferences_2d",)
    INFERENCES_2D_FIELD_NUMBER: _ClassVar[int]
    inferences_2d: _containers.RepeatedCompositeFieldContainer[Inference2d]
    def __init__(self, inferences_2d: _Optional[_Iterable[_Union[Inference2d, _Mapping]]] = ...) -> None: ...

class Inference2d(_message.Message):
    __slots__ = ("label", "confidence", "corners")
    LABEL_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    CORNERS_FIELD_NUMBER: _ClassVar[int]
    label: str
    confidence: float
    corners: _containers.RepeatedCompositeFieldContainer[_vector_pb2.Vector2]
    def __init__(self, label: _Optional[str] = ..., confidence: _Optional[float] = ..., corners: _Optional[_Iterable[_Union[_vector_pb2.Vector2, _Mapping]]] = ...) -> None: ...
