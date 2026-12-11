import sys, re
from pptx import Presentation
prs = Presentation(sys.argv[1])
out = []
out.append("""# Why Do Residual Networks Work? — Slide-by-slide script and design plan

Companion to `ResNet_Presentation.pptx`. Speaker: KHAN MD SELIM. Talk length: about 20 minutes
(slides 1–33), then questions. Slides 34–50 are backup slides, shown only if asked.
Each note has a **SAY** part (the spoken script, ~2,100 words ≈ 17–18 min at a calm pace) and an
**IF ASKED** part (detail for questions, not spoken).

## Design plan

| Element | Choice |
|---|---|
| Canvas | 16:9 widescreen (13.33 × 7.5 in) |
| Font | Inter for everything (titles 30 pt bold, body 12.5–16 pt). Free from Google Fonts — install it on the presenting PC |
| Background | white content slides; deep navy `#14233A` for cover, conclusion, thank-you and backup divider |
| Colour code | **orange `#DD6236` = plain network**, **blue `#2A6FC9` = ResNet**, on every chart, card and figure (matches the project's own figures) |
| Supporting colours | ink `#1C2430`, slate `#5B6B7F` (captions), light grey `#F2F4F7` (cards), ice blue `#DCE8F8` (answer boxes), teal `#1F8A7A` (passed / confirmed). No purple or gold |
| Motif | icons in filled circles; rounded light cards; a small blue kicker line above each title naming the section and research question |
| Charts | native, editable PowerPoint charts for the key numbers (reproduction, depth sweep, gradient spread, cross-dataset, ablations, baselines); project figures for per-layer plots |
| Transition | Fade (medium) on every slide |
| Animations | Fade-in (cards, text, charts) and Wipe-from-left (arrows, timelines, the shortcut lines). They play automatically one group after another when the slide appears, so no extra clicks are needed |
| Footer | project title · subject · both names; slide number at right |

## Timing plan

| Part | Slides | Minutes |
|---|---|---|
| Opening (cover, work split, roadmap) | 1–3 | 1.5 |
| Background (puzzle, degradation, residual idea, gradient maths, RQs) | 4–8 | 3 |
| Method (data, networks, training, probe, infrastructure, plan) | 9–14 | 3 |
| Results (reproduction, R1, R2, R5, R3, R4, baselines, demo) | 15–26 | 7.5 |
| Discussion, honesty, conclusion, references, thank you | 27–33 | 3.5 |
| Slack for slide changes, animations and a short live demo | | 1.5 |
| **Total** | | **≈ 20** |

The bracketed time at the start of each note is the target for that slide. If running a full live demo, take the time from slide 26's examples.

## Slide-by-slide script
""")
for i, s in enumerate(prs.slides, 1):
    title = None
    for sh in s.shapes:
        if sh.is_placeholder and sh.placeholder_format.type == 1:
            title = sh.text_frame.text
    DARK = {1: "Cover — Why Do Residual Networks Work?", 31: "Conclusion & Key Takeaways", 33: "Thank You", 34: "Backup slides divider"}
    if i in DARK:
        title = DARK[i]
    if not title:
        texts = [sh.text_frame.text for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
        title = max(texts[:3], key=len) if texts else f"Slide {i}"
    notes = s.notes_slide.notes_text_frame.text.strip() if s.has_notes_slide else ""
    if i == 34:
        out.append("\n## Backup slides (for questions)\n")
    out.append(f"### Slide {i}: {title.strip()}\n\n{notes}\n")
open(sys.argv[2], "w").write("\n".join(out))
