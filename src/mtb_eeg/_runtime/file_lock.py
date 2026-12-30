"""One-byte advisory locks on Windows, native flock elsewhere."""
import os

if os.name != "nt":
    from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock
else:
    import msvcrt
    LOCK_EX, LOCK_NB, LOCK_UN = 2, 4, 8

    def flock(handle, flags):
        fd = handle if isinstance(handle, int) else handle.fileno()
        pos = os.lseek(fd, 0, os.SEEK_CUR)
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            mode = msvcrt.LK_UNLCK if flags == LOCK_UN else msvcrt.LK_NBLCK
            msvcrt.locking(fd, mode, 1)
        finally:
            os.lseek(fd, pos, os.SEEK_SET)
