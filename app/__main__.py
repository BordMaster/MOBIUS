import argparse
import sys

from mobius.config import loadConfig


def main():
    ap = argparse.ArgumentParser(prog="python -m app", description="MOBIUS desktop app (development tool)")
    ap.add_argument("--live", action="store_true", help="start on the live OAK-T right away")
    ap.add_argument("--replay", metavar="FOLDER", help="start replaying this recording (path, or name in recordingsDir)")
    ap.add_argument("--samples", metavar="FOLDER", help="start on this survey folder's thermal samples")
    ap.add_argument("--ip", help="OAK-T address, default from config")
    args = ap.parse_args()
    if sum(bool(v) for v in (args.live, args.replay, args.samples)) > 1:
        ap.error("use one of --live, --replay, --samples")

    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        sys.exit("PySide6 is not installed. Run: python -m pip install -r requirements-app.txt")
    from app.window import MainWindow

    qtApp = QApplication(sys.argv[:1])
    window = MainWindow(loadConfig())
    window.show()
    if args.replay:
        window.thermal.startSource("replay", args.replay)
    elif args.samples:
        window.thermal.startSource("samples", args.samples)
    elif args.live:
        window.thermal.startSource("live", args.ip)
    elif args.ip:
        window.thermal.pathEdit.setText(args.ip)
    sys.exit(qtApp.exec())


if __name__ == "__main__":
    main()
