import math


def angularDistanceDeg(azA, elA, azB, elB):
    dAz = (azA - azB) * math.cos(math.radians((elA + elB) / 2))
    return math.hypot(dAz, elA - elB)


class Track:
    def __init__(self, det, tHost):
        self.trackId = None
        self.azDeg = det.azDeg
        self.elDeg = det.elDeg
        self.rangeM = det.rangeM
        self.tLast = tHost
        self.hits = [tHost]


class Tracker:
    def __init__(self, settings):
        self.settings = dict(settings)
        self.tracks = []
        self.nextId = 1

    def update(self, detections, tHost):
        s = self.settings
        self.tracks = [t for t in self.tracks if tHost - t.tLast <= s["dropAfterS"]]

        pairs = []
        for d, det in enumerate(detections):
            for t, track in enumerate(self.tracks):
                dist = angularDistanceDeg(det.azDeg, det.elDeg, track.azDeg, track.elDeg)
                if dist <= s["gateDeg"] and self.rangeOk(det, track):
                    pairs.append((dist, d, t))
        pairs.sort()

        matched = {}
        usedTracks = set()
        for dist, d, t in pairs:
            if d not in matched and t not in usedTracks:
                matched[d] = self.tracks[t]
                usedTracks.add(t)

        for d, det in enumerate(detections):
            track = matched.get(d)
            if track is None:
                self.tracks.append(Track(det, tHost))
                continue
            track.azDeg = det.azDeg
            track.elDeg = det.elDeg
            if det.rangeM is not None:
                track.rangeM = det.rangeM
            track.tLast = tHost
            track.hits = [h for h in track.hits if tHost - h <= s["confirmWindowS"]] + [tHost]
            if track.trackId is None and len(track.hits) >= s["confirmHits"]:
                track.trackId = self.nextId
                self.nextId += 1
            det.trackId = track.trackId
        return detections

    # only when the setting is there and both sides have a range (thermal has none)
    def rangeOk(self, det, track):
        gate = self.settings.get("rangeGateM")
        if gate is None or det.rangeM is None or track.rangeM is None:
            return True
        return abs(det.rangeM - track.rangeM) <= gate

    def confirmedIds(self):
        return [t.trackId for t in self.tracks if t.trackId is not None]
