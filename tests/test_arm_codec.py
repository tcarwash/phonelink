"""Host native C exercises exact same freestanding source cross-compiled for M0."""
import ctypes
from pathlib import Path
import shutil
import subprocess
import pytest
from phonelink.wire import packetize


@pytest.fixture(scope="module")
def c_lib(tmp_path_factory):
    cc = shutil.which("clang") or shutil.which("gcc")
    if not cc:
        pytest.skip("C compiler unavailable")
    out = tmp_path_factory.mktemp("cpl") / "codec.so"
    source = Path(__file__).resolve().parents[1] / "k6/phonelink_codec.c"
    subprocess.run([cc, "-O2", "-shared", "-fPIC", "-Wall", "-Wextra",
                    "-Werror", str(source), "-o", str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    fn = lib.pl_unpack
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint,
                   ctypes.c_void_p, ctypes.c_uint,
                   ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
                   ctypes.POINTER(ctypes.c_uint8)]
    fn.restype = ctypes.c_int
    return fn


def _unpack(fn, packet, capacity=256):
    array = (ctypes.c_uint8 * len(packet)).from_buffer_copy(packet)
    output = ctypes.create_string_buffer(capacity)
    seq = ctypes.c_uint16()
    utterance = ctypes.c_uint16()
    flags = ctypes.c_uint8()
    n = fn(array, len(packet), output, capacity,
           ctypes.byref(seq), ctypes.byref(utterance), ctypes.byref(flags))
    return n, output.value[:max(n, 0)], seq.value, utterance.value, flags.value


@pytest.mark.parametrize("phones", [
    "h@l'oU w'3:ld", "s,i:kj'u: DIs Iz 'ag s'Ev@n s'u:",
    "0123456789", "abcdefghijklmnopqrstuvwxyz", "a" * 150,
])
def test_c_roundtrip(c_lib, phones):
    packets = packetize(phones, mtu=45, utterance=123)
    out = bytearray()
    for index, pkt in enumerate(packets):
        n, piece, seq, utterance, flags = _unpack(c_lib, pkt)
        assert n >= 0
        assert n == len(piece)
        assert seq == index and utterance == 123
        out.extend(piece)
    assert out.decode("ascii") == phones


def test_c_crc(c_lib):
    original = bytearray(packetize("hello world")[0])
    original[12] ^= 4
    assert _unpack(c_lib, bytes(original))[0] == -5


def test_c_small_buffer(c_lib):
    original = packetize("123456789")[0]
    assert _unpack(c_lib, original, capacity=1)[0] == -6
