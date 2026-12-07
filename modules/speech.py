"""M8: speech commands and dictation (faster-whisper, pretrained)."""
import re, time
from datetime import datetime, timezone
from rapidfuzz import fuzz, process

MODEL_PRIMARY, MODEL_FALLBACK = 'small', 'base'   # small is the model evaluated in M8; large-v3-turbo was not tested
_models = {}

def load_model(name=MODEL_PRIMARY):
    """Loaded once and cached. GPU if CUDA is available, otherwise CPU int8."""
    if name not in _models:
        from faster_whisper import WhisperModel
        try:
            import ctranslate2
            gpu = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            gpu = False
        try:
            _models[name] = WhisperModel(name, device='cuda' if gpu else 'cpu', compute_type='float16' if gpu else 'int8')
        except Exception:
            _models[name] = WhisperModel(name, device='cpu', compute_type='int8')
    return _models[name]

def transcribe(audio, model_name=MODEL_PRIMARY, language='en'):
    """audio: file path, file-like object, or float32 16 kHz numpy array."""
    t0 = time.time()
    segments, info = load_model(model_name).transcribe(audio, language=language, beam_size=5, vad_filter=True)
    text = ' '.join(s.text.strip() for s in segments).strip()
    return {'text': text, 'model': model_name, 'language': language,
            'audio_seconds': round(info.duration, 2), 'seconds': round(time.time() - t0, 2)}

COMMANDS = {
    'enhance':         ['enhance', 'enhance image', 'improve image'],
    'detect_faces':    ['detect faces', 'find faces', 'face detection'],
    'detect_weapons':  ['detect weapons', 'find weapons', 'weapon detection'],
    'segment_stains':  ['detect stains', 'find blood stains', 'stain detection'],
    'check_tampering': ['check tampering', 'tampering check', 'is image edited'],
    'classify_scene':  ['classify scene', 'scene classification'],
    'estimate_pose':   ['estimate pose', 'body pose'],
    'generate_report': ['generate report', 'create report', 'make report'],
    'add_note':        ['add note', 'dictate note', 'start note'],
}
STOP = {'the', 'a', 'an', 'please', 'now', 'this', 'that', 'for', 'of', 'to', 'in', 'on', 'can', 'you', 'could', 'and', 'it'}

def normalize(t):
    """Lowercase, no punctuation. Also used for WER."""
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9 ]', ' ', t.lower())).strip()

def _key(t):
    return ' '.join(w for w in normalize(t).split() if w not in STOP)

_PHRASES = {_key(p): cid for cid, ps in COMMANDS.items() for p in ps}

def match_command(text, cutoff=80):
    """Returns (command_id, score, matched_phrase), or None if nothing matches well enough."""
    q = _key(text)
    if not q:
        return None
    hit = process.extractOne(q, list(_PHRASES), scorer=fuzz.token_set_ratio, score_cutoff=cutoff)
    return (_PHRASES[hit[0]], round(hit[1]), hit[0]) if hit else None

def make_note(text, exhibit_id=None, model=MODEL_PRIMARY):
    """Dictated examiner note. The text stays exactly as transcribed (shown as written in the report)."""
    return {'exhibit': exhibit_id, 'text': text.strip(), 'source': 'dictated (Whisper)', 'model': model,
            'time_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}


COMMAND_PROMPT = ('Voice commands: enhance image, detect faces, detect weapons, detect stains, '
                  'check image tampering, classify scene, estimate pose, generate report, add examiner note.')
COMMANDS['check_tampering'] += ['check image tampering']
COMMANDS['add_note'] += ['add examiner note']
_PHRASES = {_key(p): cid for cid, ps in COMMANDS.items() for p in ps}

def transcribe_command(audio, model_name=MODEL_PRIMARY):
    """Like transcribe(), but biased toward the command words. Use plain transcribe() for dictated notes."""
    t0 = time.time()
    segments, info = load_model(model_name).transcribe(audio, language='en', beam_size=5, vad_filter=True,
                                                       initial_prompt=COMMAND_PROMPT)
    text = ' '.join(s.text.strip() for s in segments).strip()
    return {'text': text, 'model': model_name, 'language': 'en',
            'audio_seconds': round(info.duration, 2), 'seconds': round(time.time() - t0, 2)}
