# run from the project root:  python -m tools.fix_m8_metrics      (safe to run twice)
import json
from pathlib import Path

mp = Path('metrics/m8_metrics.json'); m = json.load(open(mp, encoding='utf-8'))
ftp = Path('data/m8/false_trigger.json')
ft = json.load(open(ftp, encoding='utf-8')) if ftp.exists() else m.get('false_trigger_with_prompt')
if ft: m['false_trigger_with_prompt'] = ft

limits = [
    'Synthetic command clips (one TTS voice) were harder for Whisper than our own voice (62% vs 100% clean), so they are a stress test, not the headline number.',
    'WER and the synthetic-command test use added white noise; the command test v2 uses recorded classroom noise.',
    'LibriSpeech is read English by US speakers, so accents like ours are not tested.',
    'Command recordings are from a single speaker. A second speaker was recorded and evaluated earlier but is not part of the final test (see second_speaker_note).',
    'you_quiet was used to design the phrase and prompt fixes; only you_noisy (27 clips) is an independent test, so each clip is worth 3.7 percentage points.',
    'All 18 recordings split automatically into exactly three takes each; the cuts were not all checked by listening.',
    'Accuracy was measured on a Colab CPU runtime (small, int8); large-v3-turbo was never evaluated.',
    'Laptop speed was measured separately by a teammate: about 10.5 s per short command on an i5-4300U (small, int8, CPU), mostly a fixed cost because Whisper always processes a 30-second window.',
]
if ft:
    part = lambda a, b: 'not measured' if ft.get(b) is None else f'{ft.get(a)} of {ft.get(b)}'
    limits.append(f"False triggers with the command prompt: {part('librispeech_false_triggers', 'librispeech_utterances')} LibriSpeech utterances, "
                  f"{part('noise_only_false_triggers', 'noise_only_clips')} noise-only clips, {part('silence_false_triggers', 'silence_clips')} silence clips.")
else:
    limits.append('False triggers with the command prompt were not measured.')
m['limitations'] = limits

v2 = m['command_eval_v2']
v2.pop('headline_three_new_sets', None)
v2['headline_set'] = 'you_noisy'
v2['headline_accuracy'] = {c: v2['with_command_prompt'][c]['you_noisy'] for c in v2['with_command_prompt']}
v2['independence_note'] = ('Phrases and the command prompt were changed after errors seen on the original recordings (you_quiet), '
                           'so you_quiet is not an independent test. The headline numbers use you_noisy only (single speaker, 27 clips).')
v2['second_speaker_note'] = ('A second speaker was recorded and evaluated in an earlier run of the same test but is not part of the final test. '
                             'Earlier accuracy with the command prompt (clean, 20 dB, 10 dB, 5 dB): second speaker quiet 1.00, 1.00, 1.00, 0.963; '
                             'second speaker noisy 0.852, 0.852, 0.815, 0.815.')
json.dump(m, open(mp, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print(json.dumps(m['limitations'], indent=1)); print(v2['headline_accuracy']); print(m.get('false_trigger_with_prompt'))
