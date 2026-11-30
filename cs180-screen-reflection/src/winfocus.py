"""Foreground-window title on Windows via ctypes (no pywin32 needed).

Used to auto-label webcam frames: whatever app is in focus when a frame is
captured is that frame's ground-truth label.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes

_user32 = ctypes.windll.user32 if hasattr(ctypes, "windll") else None


def foreground_title() -> str:
    """Return the title text of the current foreground window ('' if none)."""
    if _user32 is None:  # non-Windows safety
        return ""
    hwnd = _user32.GetForegroundWindow()
    if not hwnd:
        return ""
    length = _user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    _user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def match_label(title: str, apps) -> str | None:
    """First app whose any `match` substring is in `title` (case-insensitive)."""
    t = title.lower()
    for app in apps:
        for needle in app.match:
            if needle.lower() in t:
                return app.label
    return None


# --- enumeration (for --list-titles) -------------------------------------
def list_visible_titles() -> list[str]:
    """All non-empty visible top-level window titles (for discovering names)."""
    if _user32 is None:
        return []
    titles: list[str] = []
    EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, _lparam):
        if not _user32.IsWindowVisible(hwnd):
            return True
        n = _user32.GetWindowTextLengthW(hwnd)
        if n > 0:
            buf = ctypes.create_unicode_buffer(n + 1)
            _user32.GetWindowTextW(hwnd, buf, n + 1)
            if buf.value.strip():
                titles.append(buf.value)
        return True

    _user32.EnumWindows(EnumProc(_cb), 0)
    # de-dup, keep order
    seen, out = set(), []
    for t in titles:
        if t not in seen:
            seen.add(t); out.append(t)
    return out


if __name__ == "__main__":
    print("Foreground window:", repr(foreground_title()))
    print("\nAll visible window titles:")
    for t in list_visible_titles():
        print("  -", t)
