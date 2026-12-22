from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class ImageFormat(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    UNKNOWN: _ClassVar[ImageFormat]
    RGB: _ClassVar[ImageFormat]
    BGR: _ClassVar[ImageFormat]
    RGBA: _ClassVar[ImageFormat]
    BGRA: _ClassVar[ImageFormat]
    GRAY: _ClassVar[ImageFormat]

class ImageCompression(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    NONE: _ClassVar[ImageCompression]
    JPEG: _ClassVar[ImageCompression]
    PNG: _ClassVar[ImageCompression]
UNKNOWN: ImageFormat
RGB: ImageFormat
BGR: ImageFormat
RGBA: ImageFormat
BGRA: ImageFormat
GRAY: ImageFormat
NONE: ImageCompression
JPEG: ImageCompression
PNG: ImageCompression

class ImageData(_message.Message):
    __slots__ = ("image", "height", "width", "format", "compression")
    IMAGE_FIELD_NUMBER: _ClassVar[int]
    HEIGHT_FIELD_NUMBER: _ClassVar[int]
    WIDTH_FIELD_NUMBER: _ClassVar[int]
    FORMAT_FIELD_NUMBER: _ClassVar[int]
    COMPRESSION_FIELD_NUMBER: _ClassVar[int]
    image: bytes
    height: int
    width: int
    format: ImageFormat
    compression: ImageCompression
    def __init__(self, image: _Optional[bytes] = ..., height: _Optional[int] = ..., width: _Optional[int] = ..., format: _Optional[_Union[ImageFormat, str]] = ..., compression: _Optional[_Union[ImageCompression, str]] = ...) -> None: ...
