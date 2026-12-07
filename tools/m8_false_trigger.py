"""Measure prompted Whisper-small false triggers on speech, noise, and silence.

Run from the project root:
    venv\\Scripts\\python.exe -m tools.m8_false_trigger
Results are written to the git-ignored data/m8/false_trigger.json.
"""

import json
import tarfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio

from modules import speech as S

DATA = Path('data/m8')
LIBRISPEECH = DATA / 'LibriSpeech' / 'dev-clean'
URL = 'https://www.openslr.org/resources/12/dev-clean.tar.gz'
SAMPLE_RATE = 16000
CLIP_SAMPLES = 3 * SAMPLE_RATE
AUDIO_SUFFIXES = {
    '.aac', '.aif', '.aiff', '.flac', '.m4a', '.mp3', '.mp4',
    '.ogg', '.opus', '.wav', '.webm', '.wma',
}


def prepare_librispeech():
    if LIBRISPEECH.is_dir():
        print(f'Using extracted dataset: {LIBRISPEECH}', flush=True)
        return
    DATA.mkdir(parents=True, exist_ok=True)
    archive = DATA / 'dev-clean.tar.gz'
    if not archive.is_file():
        partial = DATA / 'dev-clean.tar.gz.part'
        print(f'Downloading {URL} to {archive}', flush=True)
        received = 0
        next_report = 32 * 1024 * 1024
        with urlopen(URL, timeout=120) as response, partial.open('wb') as target:
            while block := response.read(1024 * 1024):
                target.write(block)
                received += len(block)
                if received >= next_report:
                    print(f'Downloaded {received / (1024 * 1024):.0f} MiB', flush=True)
                    next_report += 32 * 1024 * 1024
        partial.replace(archive)
        print(f'Download complete: {received} bytes', flush=True)
    print(f'Extracting {archive} into {DATA}', flush=True)
    with tarfile.open(archive, 'r:gz') as bundle:
        bundle.extractall(DATA, filter='data')
    if not LIBRISPEECH.is_dir():
        raise RuntimeError(f'Archive did not contain {LIBRISPEECH}')


def noise_segments():
    folder = DATA / 'noise'
    if not folder.is_dir():
        print('Skipping noise-only test: data/m8/noise does not exist.', flush=True)
        return None
    files = sorted(p for p in folder.rglob('*')
                   if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES)
    if not files:
        print('Skipping noise-only test: no audio files in data/m8/noise.', flush=True)
        return None
    recordings = []
    for path in files:
        try:
            audio = decode_audio(str(path), sampling_rate=16000)
        except Exception as exc:
            print(f'Skipping noise-only test: cannot decode {path}: {exc}', flush=True)
            return None
        recordings.append(audio)
        print(f'Decoded noise: {path} ({len(audio) / SAMPLE_RATE:.2f} seconds)', flush=True)
    noise = np.concatenate(recordings)
    if len(noise) < CLIP_SAMPLES:
        print('Skipping noise-only test: less than three seconds of decoded audio.', flush=True)
        return None
    rng = np.random.default_rng(42)
    clips = []
    for _ in range(10):
        start = int(rng.integers(0, len(noise) - CLIP_SAMPLES + 1))
        clips.append(noise[start:start + CLIP_SAMPLES])
    return clips


def check_clip(audio, label):
    text = S.transcribe_command(audio, 'small')['text']
    match = S.match_command(text)
    print(f'{label}: text={text!r}; match={match!r}', flush=True)
    return text, int(match is not None)


def main():
    for name in ('transcribe_command', 'match_command'):
        if not callable(getattr(S, name, None)):
            raise RuntimeError(f'modules/speech.py is missing {name}')
    prepare_librispeech()

    items = []
    for t in sorted(Path('data/m8/LibriSpeech/dev-clean').rglob('*.trans.txt')):
        for line in t.read_text().splitlines():
            uid, text = line.split(' ', 1)
            items.append(str(t.parent / f'{uid}.flac'))
    if len(items) < 50:
        raise RuntimeError('LibriSpeech extraction is incomplete: fewer than 50 utterances.')
    ls_items = items[::len(items) // 50][:50][:30]
    print(f'LibriSpeech: {len(items)} utterances available; using the same {len(ls_items)} as M8a.', flush=True)

    print('Loading Whisper small on CPU (int8), with the command prompt enabled.', flush=True)
    S._models['small'] = WhisperModel('small', device='cpu', compute_type='int8')
    result = {
        'prompted': True,
        'librispeech_utterances': len(ls_items),
        'librispeech_false_triggers': 0,
        'noise_only_clips': None,
        'noise_only_false_triggers': None,
        'silence_clips': 5,
        'silence_false_triggers': 0,
        'heard_examples': {'noise_only': None, 'silence': []},
    }
    for i, path in enumerate(ls_items, 1):
        audio, rate = sf.read(path, dtype='float32')
        if rate != SAMPLE_RATE:
            raise ValueError(f'{path} has sample rate {rate}, expected {SAMPLE_RATE}')
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        _, matched = check_clip(audio, f'LibriSpeech {i}/{len(ls_items)} ({Path(path).stem})')
        result['librispeech_false_triggers'] += matched

    clips = noise_segments()
    if clips is not None:
        result['noise_only_clips'] = len(clips)
        result['noise_only_false_triggers'] = 0
        result['heard_examples']['noise_only'] = []
        for i, audio in enumerate(clips, 1):
            text, matched = check_clip(audio, f'Noise-only {i}/{len(clips)}')
            result['noise_only_false_triggers'] += matched
            result['heard_examples']['noise_only'].append(text)

    for i in range(1, result['silence_clips'] + 1):
        audio = np.zeros(CLIP_SAMPLES, dtype=np.float32)
        text, matched = check_clip(audio, f'Silence {i}/{result["silence_clips"]}')
        result['silence_false_triggers'] += matched
        result['heard_examples']['silence'].append(text)

    output = DATA / 'false_trigger.json'
    with output.open('w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(f'Saved {output}', flush=True)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
