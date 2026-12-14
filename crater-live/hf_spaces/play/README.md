---
title: Agent Armageddon - play against the model
emoji: 💥
colorFrom: red
colorTo: blue
sdk: gradio
sdk_version: 5.50.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Play Agent Armageddon against a Halo-trained 3B model
---

# Agent Armageddon (internal name: crater): play against the model

Agent Armageddon is a two-player, simultaneous-move artillery game (walk, jump, bazooka or grenade with angle and power). In this Space you play one
match against our released checkpoint, `CKL/Ministral-3B-Armageddon-0.1` (folder `ckpt/step-0120`, base `mistralai/Ministral-3-3B-Base-2512`):
the model gets the same state text as the evaluation harness (prompt P1, round cap 25) and answers with a `\boxed{...}` move. An invalid
answer ends the match and counts as a loss.

The model is a small research checkpoint (about 0.17 score against a naive bot); it is not a good player and not a general assistant.
Each round is one ZeroGPU call; the engine runs on CPU.

Trained with Halo for the WhiteCircle Halo competition.

- Writeup: WRITEUP_LINK_PLACEHOLDER
- Model: https://huggingface.co/CKL/Ministral-3B-Armageddon-0.1
- Local test without GPU: `CRATER_FAKE_MODEL=1 python app.py` (random-move stub)
