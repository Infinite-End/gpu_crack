"""Bounded block I/O for the local file utilities."""
import os
import stat

BLOCK_SIZE = 1024 * 1024


def open_regular(path):
    # Avoid blocking on a FIFO before we can check the opened descriptor.
    def opener(name, flags):
        return os.open(name, flags | getattr(os, 'O_NONBLOCK', 0))

    stream = open(path, 'rb', opener=opener)
    try:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise OSError(f'需要普通文件: {path}')
    except BaseException:
        stream.close()
        raise
    return stream
