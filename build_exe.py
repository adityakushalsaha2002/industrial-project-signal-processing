#!/usr/bin/env python3
"""Build Lucent.exe (Windows) with PyInstaller.

    pip install -r requirements.txt pyinstaller pillow
    python build_exe.py

Output: dist/Lucent/Lucent.exe (keep the whole dist/Lucent folder together).
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"


def make_icon():
    """Render the in-app logo to build/lucent.ico."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, str(HERE))
    from PIL import Image
    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtCore import Qt
    import gui_app

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    pix = QtGui.QPixmap(256, 256)
    pix.fill(Qt.transparent)
    gui_app.LogoWidget(256).render(pix, QtCore.QPoint(0, 0), QtGui.QRegion(),
                                   QtWidgets.QWidget.RenderFlag.DrawChildren)
    BUILD.mkdir(exist_ok=True)
    png, ico = BUILD / "lucent.png", BUILD / "lucent.ico"
    pix.save(str(png))
    Image.open(png).save(ico, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    del app
    return ico


def main():
    ico = make_icon()
    cmd = [sys.executable, "-m", "PyInstaller", str(HERE / "gui_app.py"),
           "--noconfirm", "--clean", "--windowed", "--name", "Lucent",
           "--icon", str(ico), "--paths", str(HERE),
           "--collect-submodules", "modules",
           # the app does not plot with matplotlib; keep the build smaller
           "--exclude-module", "matplotlib", "--exclude-module", "tkinter",
           "--exclude-module", "modules.visualization",
           "--distpath", str(HERE / "dist"), "--workpath", str(BUILD / "work"),
           "--specpath", str(BUILD)]
    subprocess.run(cmd, check=True, cwd=HERE)
    print(f"\nBuilt {HERE / 'dist' / 'Lucent' / 'Lucent.exe'}")


if __name__ == "__main__":
    main()
