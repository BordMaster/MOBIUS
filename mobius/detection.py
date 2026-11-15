SENSORS = ("oakt", "oak4", "mid40")
FIELDS = ("sensor", "tHost", "azDeg", "elDeg", "widthDeg", "heightDeg", "rangeM", "score", "trackId", "extra")


class Detection:
    def __init__(self, sensor, tHost, azDeg, elDeg, widthDeg, heightDeg, score, rangeM=None,
                 trackId=None, extra=None):
        if sensor not in SENSORS:
            raise ValueError(f"unknown sensor {sensor!r}, expected one of {SENSORS}")
        self.sensor = sensor
        self.tHost = float(tHost)
        self.azDeg = float(azDeg)
        self.elDeg = float(elDeg)
        self.widthDeg = float(widthDeg)
        self.heightDeg = float(heightDeg)
        self.rangeM = None if rangeM is None else float(rangeM)
        self.score = float(score)
        self.trackId = trackId
        self.extra = dict(extra) if extra else {}

    def toDict(self):
        d = {name: getattr(self, name) for name in FIELDS}
        d["extra"] = dict(self.extra)
        return d

    @staticmethod
    def fromDict(d):
        return Detection(**{name: d[name] for name in FIELDS if name in d})

    def __eq__(self, other):
        return isinstance(other, Detection) and self.toDict() == other.toDict()

    def __repr__(self):
        return f"Detection({self.toDict()})"
