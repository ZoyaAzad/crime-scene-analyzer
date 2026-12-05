"""M8 in the app (modules/speech.py, notebooks M8a/M8b): a recording becomes a transcript, then either
- a command: matched to a phrase list, shown to the examiner, and run only after they confirm it, or
- an examiner note: shown in an editable box, added when the examiner confirms; the report says whether it was corrected.
Nothing heard by the microphone changes the analysis on its own."""
import hashlib, io
from datetime import datetime, timezone

# command id (modules/speech.COMMANDS) -> (what the app does, sidebar switches it turns on)
ACTIONS = {
    "segment_stains":  ("Detect blood stains (M2)", {"an_m2": True}),
    "detect_faces":    ("Detect faces / persons + posture", {"an_faces": True}),
    "estimate_pose":   ("Detect faces / persons + posture", {"an_faces": True}),
    "classify_scene":  ("Scene category (M3)", {"an_event": True}),
    "check_tampering": ("Tampering check (M4)", {"an_integ": True}),
    "detect_weapons":  ("Weapon proximity (rule-based, experimental)", {"an_weapon": True}),
    "enhance":         ("Histogram equalization on the image in view", {"ed_hist": True}),
    "generate_report": ("Generate the forensic report", {}),
    "add_note":        ("Switch to note dictation", {}),
}
EXAMPLES = "detect stains · detect faces · classify scene · check tampering · enhance image · generate report · add note"


def listen(data, mode):
    """Audio bytes -> transcript. mode 'command' adds the matched command (or None)."""
    from modules import speech
    if mode == "note":
        r = speech.transcribe(io.BytesIO(data))
    else:   # biased toward the command words, as evaluated in M8b ("with_command_prompt")
        r = speech.transcribe_command(io.BytesIO(data))
        hit = speech.match_command(r["text"])
        r["command"] = None if hit is None else {"id": hit[0], "score": hit[1], "phrase": hit[2],
                                                  "action": ACTIONS[hit[0]][0]}
    r["mode"], r["sha256"] = mode, hashlib.sha256(data).hexdigest()
    return r


def note(transcript, text, exhibit_id, model):
    """A dictated note as it goes in the report: the final text, and the transcript if the examiner changed it."""
    from modules.speech import make_note
    n = make_note(text, exhibit_id, model)
    n["source"] = f"dictated (Whisper {model}, M8)"
    if " ".join(text.split()) != " ".join(transcript.split()):
        n["corrected"], n["transcript"] = True, transcript.strip()
    return n


def command_record(r):
    """One line for the processing log (section 14)."""
    c = r["command"]
    return {"time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"), "heard": r["text"],
            "command": c["id"], "match_score": c["score"], "model": r["model"]}
