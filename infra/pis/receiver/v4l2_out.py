"""Minimal V4L2 output-device writer.

Writes raw frame bytes into a v4l2loopback /dev/videoN node so that any
consumer (OpenCV VideoCapture, ffmpeg, the team's real camera code) reads
them back as if from a USB camera.

We drive the device with two ioctls (VIDIOC_G_FMT then VIDIOC_S_FMT) to pin
the pixel format / geometry, then stream frames with plain os.write(). No
external deps -- only ctypes + fcntl, which are in the stdlib. This keeps the
receiver dependency-light so it runs on a bare Pi.

Supported pixel formats: YUYV (YUY2), GRAY8 (GREY), MJPG.
"""

from __future__ import annotations

import ctypes
import fcntl
import os

# ---- V4L2 pixel formats (fourcc, little-endian packed into a u32) ----------


def _fourcc(a: str, b: str, c: str, d: str) -> int:
    return ord(a) | (ord(b) << 8) | (ord(c) << 16) | (ord(d) << 24)


PIXFMT = {
    "YUYV": _fourcc("Y", "U", "Y", "V"),  # packed YUV 4:2:2, 16 bpp
    "GRAY8": _fourcc("G", "R", "E", "Y"),  # 8 bpp greyscale
    "MJPG": _fourcc("M", "J", "P", "G"),  # motion JPEG
}

# bytes-per-frame for raw formats (MJPG is variable -> None)
FRAME_BYTES = {
    "YUYV": lambda w, h: w * h * 2,
    "GRAY8": lambda w, h: w * h * 1,
    "MJPG": lambda w, h: None,
}

V4L2_BUF_TYPE_VIDEO_OUTPUT = 2
V4L2_FIELD_NONE = 1
V4L2_COLORSPACE_SRGB = 8


class v4l2_pix_format(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("pixelformat", ctypes.c_uint32),
        ("field", ctypes.c_uint32),
        ("bytesperline", ctypes.c_uint32),
        ("sizeimage", ctypes.c_uint32),
        ("colorspace", ctypes.c_uint32),
        ("priv", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("ycbcr_enc", ctypes.c_uint32),
        ("quantization", ctypes.c_uint32),
        ("xfer_func", ctypes.c_uint32),
    ]


class _fmt_union(ctypes.Union):
    # v4l2_format.fmt is a big union; we only need the pix member plus padding.
    # The kernel union is 200 bytes (raw_data[200]).
    _fields_ = [("pix", v4l2_pix_format), ("raw", ctypes.c_ubyte * 200)]


class v4l2_format(ctypes.Structure):
    # The kernel struct is 208 bytes on 64-bit: u32 type, then 4 bytes of
    # padding to 8-byte-align the union, then the 200-byte union. ctypes won't
    # insert that padding for a u32-aligned union, so add it explicitly -- the
    # ioctl request number encodes sizeof(struct), so it MUST be exactly 208 or
    # the driver returns ENOTTY (Errno 25).
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("fmt", _fmt_union),
    ]


# ioctl direction bits (asm-generic): _IOWR('V', 4/5, struct v4l2_format)
_IOC_WRITE = 1
_IOC_READ = 2
_IOC_NRBITS = 8
_IOC_TYPEBITS = 8
_IOC_SIZEBITS = 14
_IOC_NRSHIFT = 0
_IOC_TYPESHIFT = _IOC_NRSHIFT + _IOC_NRBITS
_IOC_SIZESHIFT = _IOC_TYPESHIFT + _IOC_TYPEBITS
_IOC_DIRSHIFT = _IOC_SIZESHIFT + _IOC_SIZEBITS


def _iowr(typ: int, nr: int, size: int) -> int:
    return (
        ((_IOC_READ | _IOC_WRITE) << _IOC_DIRSHIFT)
        | (typ << _IOC_TYPESHIFT)
        | (nr << _IOC_NRSHIFT)
        | (size << _IOC_SIZESHIFT)
    )


VIDIOC_G_FMT = _iowr(ord("V"), 4, ctypes.sizeof(v4l2_format))
VIDIOC_S_FMT = _iowr(ord("V"), 5, ctypes.sizeof(v4l2_format))


class V4L2Output:
    """Open a v4l2loopback node for output and stream frames into it."""

    def __init__(self, device: str, width: int, height: int, pixfmt: str):
        if pixfmt not in PIXFMT:
            raise ValueError(f"unsupported pixfmt {pixfmt!r}; choose from {list(PIXFMT)}")
        self.device = device
        self.width = width
        self.height = height
        self.pixfmt = pixfmt
        # Open write-only. With exclusive_caps=1, opening O_RDWR makes
        # v4l2loopback treat this opener as wanting the CAPTURE side too, which
        # then collides with a real capture consumer (cscore): its REQBUFS/S_FMT
        # return EBUSY. O_WRONLY keeps us purely on the OUTPUT side so the
        # capture consumer owns the capture side independently.
        self.fd = os.open(device, os.O_WRONLY)
        self._set_format()

    def _set_format(self) -> None:
        fmt = v4l2_format()
        fmt.type = V4L2_BUF_TYPE_VIDEO_OUTPUT
        # G_FMT first so the driver fills defaults we don't override
        fcntl.ioctl(self.fd, VIDIOC_G_FMT, fmt)
        pix = fmt.fmt.pix
        pix.width = self.width
        pix.height = self.height
        pix.pixelformat = PIXFMT[self.pixfmt]
        pix.field = V4L2_FIELD_NONE
        pix.colorspace = V4L2_COLORSPACE_SRGB
        if self.pixfmt == "YUYV":
            pix.bytesperline = self.width * 2
            pix.sizeimage = self.width * self.height * 2
        elif self.pixfmt == "GRAY8":
            pix.bytesperline = self.width
            pix.sizeimage = self.width * self.height
        else:  # MJPG variable size
            pix.bytesperline = 0
            pix.sizeimage = self.width * self.height * 2
        fcntl.ioctl(self.fd, VIDIOC_S_FMT, fmt)
        # remember what the driver actually accepted
        self.sizeimage = fmt.fmt.pix.sizeimage

    def write(self, frame: bytes) -> None:
        os.write(self.fd, frame)

    def close(self) -> None:
        try:
            os.close(self.fd)
        except OSError:
            pass

    def __enter__(self) -> "V4L2Output":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
