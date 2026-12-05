# Test set review (5 Dec 2026)

19 images from TV productions and the web, collected for testing only (never used for training).
They are not camera originals: no EXIF, already recompressed, some carry logos or watermarks.
Run: `python run_case.py <folder>`, all modules, laptop CPU. Masks were checked by eye; there are no pixel labels,
so these are observations, not metrics.

| Exhibit | Image | M2 stains (regions / % of frame) | HSV baseline | M3 event | M4 score | M5 posture |
|---|---|---|---|---|---|---|
| EX-001 | 1.jpg (three-panel bathroom/room scene) | 15 / 7.4% | 15 / 13.2% | Shooting 0.54 | 0.92 | no person |
| EX-002 | Staged blood on woman standing | 1 / 10.7% | 104 / 6.8% | Normal 0.72 | 0.00 | standing |
| EX-003 | Blood on road-like surface | 12 / 22.6% | 11 / 7.3% | Assault 0.64 | 0.91 | no person |
| EX-004 | blood.jpg (pool next to pistol) | 1 / 42.5% | 3 / 22.4% | Robbery 1.00 | 0.00 | no person |
| EX-005 | Blood on carpet-like surface | 6 / 7.9% | 6 / 5.5% | Assault 1.00 | 0.00 | standing (no person in image) |
| EX-006 | Blood at a man's mouth (series scene) | 1 / 4.3% | 18 / 4.0% | Arson 1.00 | 0.00 | unknown |
| EX-007 | blood_stain.PNG (crime tape) | 8 / 23.4% | 5 / 7.4% | Arson 0.68 | 0.00 | no person |
| EX-008 | Bullet holes on glass (no blood) | 1 / 30.9% | 0 / 0.0% | Robbery 0.95 | 0.00 | no person |
| EX-009 | Edible fake blood, spoon and glass | 8 / 22.5% | 13 / 2.9% | Normal 0.88 | 0.89 | no person |
| EX-010 | faces.png (group, no blood) | 0 / 0.0% | 0 / 0.0% | Normal 1.00 | 0.00 | standing |
| EX-011 | Fake crime scene, person, some blood | 0 / 0.0% | 8 / 1.6% | Assault 1.00 | 0.00 | standing |
| EX-012 | Ketchup on marble | 3 / 29.3% | 15 / 3.6% | Normal 0.98 | 0.00 | no person |
| EX-013 | Person lying (drama scene) | 3 / 2.3% | 19 / 1.6% | Robbery 0.99 | 0.00 | unknown |
| EX-014 | Man lying with blood (drama scene) | 3 / 23.0% | 5 / 12.1% | Normal 0.99 | 0.00 | unknown |
| EX-015 | Man unconscious, no blood | 1 / 6.1% | 5 / 3.0% | Normal 1.00 | 0.00 | unknown |
| EX-016 | Red paint on stone (30 MP) | 8 / 18.4% | 359 / 1.4% | Normal 1.00 | skipped (now >13 MP) | no person |
| EX-017 | Blood spots on wall (spatter analysis board) | 6 / 2.5% | 0 / 0.0% | Normal 1.00 | 0.92 | no person |
| EX-018 | Woman, small splatter on face (.avif) | 1 / 11.5% | 3 / 0.1% | Normal 1.00 | 0.00 | unknown |
| EX-019 | Woman lying in blood, side angle | 3 / 6.1% | 16 / 6.5% | Robbery 1.00 | 0.00 | lying |

## Observations

**M2 blood segmentation (YOLO26s-seg)**
- Good outlines on clear stains and pools: EX-002, 003, 004, 005, 007, 009, 014, 019.
- Correct empty result on an image without blood: EX-010.
- False positives: dark glass with bullet holes and no red at all (EX-008, 31% of frame); a maroon shirt (EX-015);
  a red-brown wooden table (EX-001); neck and collar instead of small splatter (EX-018).
- Misses: small drops (EX-001), small dark stains on concrete (EX-011).
- Ketchup (EX-012) and red paint (EX-016) are segmented as stains. Appearance alone cannot separate them from blood,
  which is why the report says "consistent with blood; no chemical test was made".
- The HSV baseline marks skin, hair and vegetation (EX-002: 104 regions) and misses dark stains.

**M3 event classification**: no useful signal on these images. Bloody scenes are "Normal" with 0.99 to 1.00, a pool of
blood next to a pistol is "Robbery 1.00", a mouth injury is "Arson 1.00". Confirms the domain gap between surveillance
video frames (training) and still scene photographs. Confidence values are not calibrated for this kind of image.

**M4 tampering**: scores are close to on/off (0.89 to 0.92 on four images, 0.00 on the rest). Web images have unknown
editing history, so these numbers cannot be checked; M4 is not evaluated on this set.

**M5 posture**: "lying" found in 1 of 5 images of lying people (EX-019); the others return "unknown" because close-ups
hide hips or knees, which is the intended safe answer. One false person detection on an image with no person (EX-005).

## Speed (laptop CPU, no GPU)
- Model loading on the first image: about 35 s (first ever run also downloads the DINOv3 and pose weights).
- Typical image (0.1 to 1.4 MP): 2 to 8 s for all modules; M4 takes most of it (0.3 to 6 s).
- 30 MP photo: M4 alone took 117 s, so M4 now skips images above 13 MP and the report says so.

## M7 narrative on the laptop (3-image case)
- Qwen3-1.7B + LoRA in bfloat16 on CPU: 67 s to load, about 4 GB of memory, about 47 s per group of 3 facts
  (about 1 token per second; batching did not help). About 1.5 minutes per exhibit.
- 6 of 6 sentence groups passed the rule-based check, but one dropped the hedge: "consistent with robbery" became
  "EX-003 is a robbery scene". A hedge rule was added: a sentence must keep "consistent with" / "no event category"
  when its facts use them, otherwise the template sentence is used.
- Not caught by any rule: a sentence that reverses a relation using only words from the facts
  (e.g. "it covers 6.08% of the stain"). Needs an NLI check; listed as a limitation.
