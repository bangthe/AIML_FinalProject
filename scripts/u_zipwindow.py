"""zip 안에 '압축 없이' 들어 있는 zip(videos.zip)을 통째로 풀지 않고 바로 여는 도우미."""
import io
import struct
import zipfile


class FileWindow(io.RawIOBase):
    """큰 파일의 [start, start+size) 구간만 하나의 파일처럼 보이게 한다."""

    def __init__(self, path, start, size):
        self.f, self.start, self.size, self.pos = open(path, "rb"), start, size, 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n < 0 or self.pos + n > self.size:
            n = max(self.size - self.pos, 0)
        self.f.seek(self.start + self.pos)
        data = self.f.read(n)
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def open_inner_zip(outer_path, member):
    outer = zipfile.ZipFile(outer_path)
    info = outer.getinfo(member)
    assert info.compress_type == zipfile.ZIP_STORED, "안쪽 zip이 압축되어 있으면 이 방법을 못 쓴다"
    with open(outer_path, "rb") as f:                       # 로컬 헤더 길이를 읽어 데이터 시작 위치 계산
        f.seek(info.header_offset)
        h = f.read(30)
        name_len, extra_len = struct.unpack("<HH", h[26:30])
    start = info.header_offset + 30 + name_len + extra_len
    return zipfile.ZipFile(io.BufferedReader(FileWindow(outer_path, start, info.file_size), 1 << 20))
