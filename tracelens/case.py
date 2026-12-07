"""Case and exhibit records. Every module writes its output into one JSON dict per image."""
import hashlib, io, json
from datetime import datetime, timezone
from PIL import Image


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def log(rec, step, **params):
    # add one line to the processing log of a case or an exhibit
    rec["log"].append({"time": now(), "step": step, "params": params})


CASE_FIELDS = {"case_number": "Case number", "location": "Scene location", "incident_date": "Incident date",
               "victim_name": "Victim / subject", "suspect_name": "Suspect (if known)",
               "scene_description": "Scene description"}


def new_case(examiner="Examiner", notes="", info=None):
    """info: optional case form fields (CASE_FIELDS), entered by the examiner and reported as entered."""
    case = {"case_id": datetime.now().strftime("TL-%Y%m%d-%H%M%S"), "examiner": examiner,
            "created": now(), "notes": notes, "info": {k: v for k, v in (info or {}).items() if v},
            "exhibits": [], "log": []}
    log(case, "case opened", examiner=examiner)
    return case


def _exif(img):
    exif = img.getexif()
    sub = exif.get_ifd(0x8769)  # Exif sub-directory holds the capture time
    return {"camera": " ".join(filter(None, [exif.get(271), exif.get(272)])) or None,
            "taken": sub.get(36867), "gps": bool(exif.get_ifd(0x8825))}


def add_exhibit(case, name, data):
    """Register one image. The original bytes are only hashed, never changed."""
    img = Image.open(io.BytesIO(data))
    ex = {"id": f"EX-{len(case['exhibits']) + 1:03d}", "file": name,
          "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
          "size": list(img.size), "exif": _exif(img),
          "modules": {}, "detections": [], "log": [], "_bytes": data}
    log(ex, "registered", note="original file hashed and left unmodified")
    case["exhibits"].append(ex)
    return ex


def to_json(case):
    # keys that start with "_" hold raw bytes/arrays, so they are left out of the JSON
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if not k.startswith("_")}
        return [clean(v) for v in o] if isinstance(o, list) else o
    return json.dumps(clean(case), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))