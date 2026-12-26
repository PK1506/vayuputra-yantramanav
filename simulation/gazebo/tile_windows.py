"""Tile the Gazebo and RViz windows belonging to this launcher on XWayland."""

import ctypes as c
import re
import subprocess
import sys
import time
from pathlib import Path


def client_windows():
    root = subprocess.check_output(['xprop', '-root', '_NET_CLIENT_LIST'], text=True)
    for window in re.findall(r'0x[0-9a-f]+', root):
        props = subprocess.run(
            ['xprop', '-id', window, '_NET_WM_PID', 'WM_CLASS'],
            capture_output=True, text=True,
        ).stdout
        pid = re.search(r'_NET_WM_PID.*?=\s*(\d+)', props)
        if pid:
            yield int(window, 16), int(pid[1]), props


def descendant(pid, parent):
    while pid > 1:
        if pid == parent:
            return True
        try:
            stat = Path(f'/proc/{pid}/stat').read_text()
        except OSError:
            return False
        pid = int(stat.rsplit(')', 1)[1].split()[1])
    return False


class ClientMessage(c.Structure):
    _fields_ = [
        ('type', c.c_int), ('serial', c.c_ulong), ('send_event', c.c_int),
        ('display', c.c_void_p), ('window', c.c_ulong), ('message_type', c.c_ulong),
        ('format', c.c_int), ('data', c.c_long * 5),
    ]


class Event(c.Union):
    _fields_ = [('message', ClientMessage), ('padding', c.c_long * 24)]


def tile(gazebo, rviz):
    x11 = c.CDLL('libX11.so.6')
    x11.XOpenDisplay.argtypes = [c.c_char_p]
    x11.XOpenDisplay.restype = c.c_void_p
    x11.XDefaultRootWindow.argtypes = [c.c_void_p]
    x11.XDefaultRootWindow.restype = c.c_ulong
    for method in (x11.XDefaultScreen, x11.XFlush, x11.XCloseDisplay):
        method.argtypes = [c.c_void_p]
    for method in (x11.XDisplayWidth, x11.XDisplayHeight):
        method.argtypes = [c.c_void_p, c.c_int]
    x11.XInternAtom.argtypes = [c.c_void_p, c.c_char_p, c.c_int]
    x11.XInternAtom.restype = c.c_ulong
    x11.XSendEvent.argtypes = [c.c_void_p, c.c_ulong, c.c_int, c.c_long, c.POINTER(Event)]
    display = x11.XOpenDisplay(None)
    if not display:
        raise RuntimeError('No XWayland display available for window tiling')
    root = x11.XDefaultRootWindow(display)
    screen = x11.XDefaultScreen(display)
    width = x11.XDisplayWidth(display, screen)
    height = x11.XDisplayHeight(display, screen)

    def atom(name):
        return x11.XInternAtom(display, name.encode(), 0)

    def send(window, kind, *values):
        event = Event()
        event.message = ClientMessage(33, 0, 1, display, window, atom(kind), 32, (c.c_long * 5)(*values))
        x11.XSendEvent(display, root, 0, (1 << 19) | (1 << 20), c.byref(event))

    split = round(width * 0.53)
    try:
        for window, x, box_width in ((gazebo, 0, split), (rviz, split, width - split)):
            send(window, '_NET_WM_STATE', 0, atom('_NET_WM_STATE_MAXIMIZED_VERT'),
                 atom('_NET_WM_STATE_MAXIMIZED_HORZ'), 2, 0)
            send(window, '_NET_MOVERESIZE_WINDOW', 0x2F00, x + 8, 73, box_width - 16, max(300, height - 92))
            send(window, '_NET_ACTIVE_WINDOW', 2, 0, 0, 0, 0)
        x11.XFlush(display)
    finally:
        x11.XCloseDisplay(display)


def main():
    gazebo_pid, rviz_pid = map(int, sys.argv[1:3])
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        windows = list(client_windows())
        gazebo = next((w for w, pid, props in windows if 'gz-sim-gui' in props and descendant(pid, gazebo_pid)), 0)
        rviz = next((w for w, pid, props in windows if 'rviz2' in props and descendant(pid, rviz_pid)), 0)
        if gazebo and rviz:
            tile(gazebo, rviz)
            print(f'Tiled Gazebo ({gazebo:#x}) and RViz ({rviz:#x})')
            return
        time.sleep(0.5)
    raise RuntimeError('One or both application windows did not open in time')


if __name__ == '__main__':
    main()
