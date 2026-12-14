# Hugging Face repo id rename map (2026-12-14)

Display name: Agent Armageddon (internal name: crater). Done with `HfApi.move_repo`; visibility unchanged; the old ids redirect (verified: metadata call and file download via the old id for every repo, including `ckpt/step-0120/config.json` of the submitted model).

| type | old id | new id | visibility |
|---|---|---|---|
| model | CKL/crater-t2-sft-ckpts | CKL/agent-armageddon-t2-sft-ckpts | public |
| model | CKL/crater-t2p-ckpts | CKL/agent-armageddon-t2p-ckpts | public |
| model | CKL/crater-t4-selfplay-ckpts | CKL/agent-armageddon-t4-selfplay-ckpts | public |
| model | CKL/crater-t5-ckpts | CKL/agent-armageddon-t5-ckpts | public |
| model | CKL/crater-a1-condensed-ckpts | CKL/agent-armageddon-a1-condensed-ckpts | public |
| model | CKL/crater-a2-moveonly-ckpts | CKL/agent-armageddon-a2-moveonly-ckpts | public |
| model | CKL/crater-t4-partial-from-t2final-ckpts | CKL/agent-armageddon-t4-partial-from-t2final-ckpts | public |
| model | CKL/crater-t4c-hp-ckpts | CKL/agent-armageddon-t4c-hp-ckpts | public |
| dataset | CKL/crater-teacher-v1 | CKL/agent-armageddon-teacher-v1 | private |
| dataset | CKL/crater-teacher-locked-v3 | CKL/agent-armageddon-teacher-locked-v3 | private |
| dataset | CKL/crater-artifacts | CKL/agent-armageddon-artifacts | private |
| space | CKL/crater-play | CKL/agent-armageddon-play | private |
| space | CKL/crater-report | CKL/agent-armageddon-report | private |

Not renamed (private small repos): crater-t2-sft, crater-t4-selfplay, crater-a1-condensed, crater-a2-moveonly, crater-upload-test, crater-upload-smoke-test. Hf_card file names under competition/hf_cards/ keep the old names (code maps to them).
