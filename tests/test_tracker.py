import json

from mobius.config import DEFAULT_PATH
from mobius.detection import Detection
from mobius.tracker import Tracker, angularDistanceDeg

SETTINGS = json.loads(DEFAULT_PATH.read_text())["tracker"]
FRAME_S = 0.06


def makeDet(az, el, tHost, sensor="oakt"):
    return Detection(sensor, tHost, az, el, 0.5, 0.5, 0.8)


def step(tracker, tHost, *bearings):
    return tracker.update([makeDet(az, el, tHost) for az, el in bearings], tHost)


def testAngularDistance():
    assert angularDistanceDeg(0.0, 0.0, 3.0, 4.0) < 5.0
    assert angularDistanceDeg(10.0, 0.0, 10.0, 2.0) == 2.0
    assert angularDistanceDeg(5.0, 1.0, 5.0, 1.0) == 0.0


def testBlobInConsecutiveFramesIsConfirmedAndKeepsItsId():
    tracker = Tracker(SETTINGS)
    ids = []
    for i in range(10):
        dets = step(tracker, 50.0 + i * FRAME_S, (5.0 + 0.2 * i, -2.0))
        ids.append(dets[0].trackId)
    assert ids[:2] == [None, None]
    assert ids[2] is not None
    assert set(ids[2:]) == {ids[2]}


def testBlobSeenOnceIsNeverConfirmed():
    tracker = Tracker(SETTINGS)
    assert step(tracker, 10.0, (5.0, 0.0))[0].trackId is None
    for i in range(1, 30):
        assert step(tracker, 10.0 + i * FRAME_S) == []
    assert tracker.confirmedIds() == []
    assert tracker.tracks == []
    assert step(tracker, 20.0, (5.0, 0.0))[0].trackId is None


def testSlowHitsAreNotConfirmed():
    tracker = Tracker(SETTINGS)
    for i in range(6):
        assert step(tracker, 10.0 + i * 0.4, (5.0, 0.0))[0].trackId is None


def testUnevenFrameSpacingStillConfirms():
    tracker = Tracker(SETTINGS)
    times = [0.0, 0.058, 0.4]
    ids = [step(tracker, 30.0 + t, (5.0, 0.0))[0].trackId for t in times]
    assert ids[:2] == [None, None] and ids[2] is not None
    assert step(tracker, 30.4 + 0.65, (5.0, 0.0))[0].trackId == ids[2]


def testTwoTargetsKeepSeparateIds():
    tracker = Tracker(SETTINGS)
    for i in range(6):
        dets = step(tracker, i * FRAME_S, (-10.0, 0.0), (10.0, 1.0))
    left, right = dets
    assert left.trackId is not None and right.trackId is not None
    assert left.trackId != right.trackId
    dets = step(tracker, 6 * FRAME_S, (10.1, 1.0), (-10.1, 0.0))
    assert [d.trackId for d in dets] == [right.trackId, left.trackId]


def testDetectionOutsideTheGateStartsANewTrack():
    tracker = Tracker(SETTINGS)
    for i in range(3):
        dets = step(tracker, i * FRAME_S, (0.0, 0.0))
    assert dets[0].trackId is not None
    far = step(tracker, 3 * FRAME_S, (SETTINGS["gateDeg"] + 1.0, 0.0))
    assert far[0].trackId is None


def testTrackIsDroppedAfterTheMissTime():
    tracker = Tracker(SETTINGS)
    for i in range(3):
        first = step(tracker, i * FRAME_S, (0.0, 0.0))[0].trackId
    tLater = 3 * FRAME_S + SETTINGS["dropAfterS"] + 0.5
    ids = [step(tracker, tLater + i * FRAME_S, (0.0, 0.0))[0].trackId for i in range(3)]
    assert ids[:2] == [None, None]
    assert ids[2] is not None and ids[2] != first


def testWorksAcrossSensors():
    tracker = Tracker(SETTINGS)
    sensors = ["oakt", "mid40", "oak4"]
    for i, sensor in enumerate(sensors):
        dets = tracker.update([makeDet(4.0, 1.0, i * FRAME_S, sensor)], i * FRAME_S)
    assert dets[0].trackId is not None


def stepRanges(tracker, tHost, *targets):
    dets = [Detection("mid40", tHost, az, 0.0, 0.5, 0.5, 0.8, rangeM=rangeM) for az, rangeM in targets]
    return tracker.update(dets, tHost)


def testRangeGateKeepsTargetsOnTheSameBearingApart():
    tracker = Tracker({**SETTINGS, "rangeGateM": 2.0})
    for i in range(3):
        dets = stepRanges(tracker, 50.0 + i * FRAME_S, (5.0, 20.0 if i % 2 == 0 else 30.0))
        assert dets[0].trackId is None
    assert sorted(t.rangeM for t in tracker.tracks) == [20.0, 30.0]

    both = Tracker({**SETTINGS, "rangeGateM": 2.0})
    for i in range(4):
        dets = stepRanges(both, 50.0 + i * FRAME_S, (5.0, 20.0 + 0.3 * i), (5.0, 30.0))
    assert sorted(d.trackId for d in dets) == [1, 2]
    assert sorted(round(t.rangeM, 1) for t in both.tracks) == [20.9, 30.0]


def testWithoutARangeGateOnlyTheBearingCounts():
    for settings in ({**SETTINGS, "rangeGateM": None}, {k: v for k, v in SETTINGS.items() if k != "rangeGateM"}):
        tracker = Tracker(settings)
        for i in range(3):
            dets = stepRanges(tracker, 50.0 + i * FRAME_S, (5.0, 20.0 if i % 2 == 0 else 30.0))
        assert dets[0].trackId == 1


def testRangeGateIsSkippedWhenOneSideHasNoRange():
    tracker = Tracker({**SETTINGS, "rangeGateM": 2.0})
    stepRanges(tracker, 50.0, (5.0, 20.0))
    step(tracker, 50.0 + FRAME_S, (5.0, 0.0))
    dets = stepRanges(tracker, 50.0 + 2 * FRAME_S, (5.0, 20.5))
    assert dets[0].trackId == 1
    assert tracker.tracks[0].rangeM == 20.5
