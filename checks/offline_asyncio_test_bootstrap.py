"""Bootstrap code for model-free CLI fixtures; no change to production asyncio."""
WINDOWS_WAKE_PAIR = """
import sys
if sys.platform == 'win32':
    import atexit, socket
    # Windows builds asyncio's private self-wakeup pipe with a loopback connect.
    # Reserve one connected pair before the application's no-connect guard is armed.
    _wake_pair = socket.socketpair()
    for _endpoint in _wake_pair:
        atexit.register(_endpoint.close)
    _native_pair = socket.socketpair
    def _take_wake_pair(*args, **kwargs):
        socket.socketpair = _native_pair
        if args or kwargs:
            raise AssertionError('unexpected asyncio wakeup socketpair arguments')
        return _wake_pair
    socket.socketpair = _take_wake_pair
"""
