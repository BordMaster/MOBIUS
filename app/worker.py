import time

from PySide6.QtCore import QObject, QTimer, Signal, Slot

EMIT_EVERY_S = 1 / 40


# Runs one session on a worker thread. Works with any session that has step(), wantsStep(),
# delayS(), status() and close(). Everything the window wants from the session arrives
# through call() as a queued signal, so only this thread ever touches the session.
class SessionWorker(QObject):
    result = Signal(object)
    status = Signal(object)
    failed = Signal(str)

    def __init__(self, session):
        super().__init__()
        self.session = session
        self.pending = None
        self.lastEmit = 0.0
        self.lastStatus = None
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.tick)

    @Slot(str, object)
    def call(self, name, args):
        self.run(getattr(self.session, name), args, True)

    @Slot()
    def tick(self):
        self.run(self.session.step, (), False)

    def run(self, method, args, showNow):
        try:
            out = method(*args)
        except Exception as e:
            out = None
            self.failed.emit(str(e))
        if out is not None:
            self.pending = out
        more = self.session.wantsStep()
        now = time.monotonic()
        # a replay at max speed makes frames faster than the window can draw them
        if self.pending is not None and (showNow or not more or now - self.lastEmit >= EMIT_EVERY_S):
            self.result.emit(self.pending)
            self.pending = None
            self.lastEmit = now
        status = self.session.status()
        if status != self.lastStatus:
            self.lastStatus = status
            self.status.emit(status)
        if more:
            self.timer.start(int(self.session.delayS() * 1000))
        else:
            self.timer.stop()

    @Slot()
    def shutdown(self):
        self.timer.stop()
        self.session.close()
        self.thread().quit()
