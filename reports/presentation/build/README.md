# Building the presentation

1. `npm install pptxgenjs react-icons react react-dom sharp`
2. `SKILL=<pptx skill dir> NODE_PATH=./node_modules node build.js <repo root> raw.pptx` — slides, native charts and speaker notes (`notes.js`). `SKILL` points to the folder holding `scripts/apply_theme.js`, which writes the colour theme.
3. `python animate.py raw.pptx ResNet_Presentation.pptx` — adds the fade transition to every slide and the entrance animations (shapes named `A<order><fade|wipe>_…`).
4. `python make_script.py ResNet_Presentation.pptx SCRIPT_AND_DESIGN_PLAN.md` — exports the design plan and the speaker script.

All numbers come from `results/tables/*` and `PROJECT_LOG.md`.
