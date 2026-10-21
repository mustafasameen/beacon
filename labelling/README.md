# Labelling page

A page where experts label analysis packets blind, in two stages, saving to the page's own storage
on claude.ai.

| File | What it is |
|---|---|
| `index.html` | The page, published as an artifact. It reaches storage only through `claude.use("db")` and `claude.use("user")`. |
| `packets_to_db.py` | Turns a `make_label_packets.py --dest` folder into `db_docs.json` and `images.json`. |
| `mock.html` | `index.html` with an in-memory store and two fake viewers, for clicking through locally. Generated. |
| `mock_runtime.js`, `build_mock.py` | The in-memory store, and the script that writes `mock.html` from it and `index.html`. |
| `tests/` | `pytest labelling/tests`: the converter, the page's source, and a headless run of the mock. |

## Publishing

Declare these capabilities when publishing `index.html`:

```json
{
  "db": {"rules": [
    {"path": "", "read": "view", "write": "owner"},
    {"path": "config", "read": "view", "write": "owner"},
    {"path": "packets", "read": "view", "write": "owner"},
    {"path": "labels", "read": "owner", "write": "owner"},
    {"path": "labels/{self}", "read": "interact", "write": "interact"}
  ]},
  "user": {},
  "assets": {}
}
```

Notes on these rules:

- `labels/{self}` needs its own `read`. Left unset, it would inherit `owner` from `labels`, and
  experts could not read back their own drafts.
- The root rule stops experts from writing anywhere except their own `labels/<id>/`.
- `assets` is needed only so the images can be uploaded to the page.

Experts must be shared at **Contributor** level. Viewers and Commenters cannot write at all, and
neither can signed-in visitors from outside the organization. An outside expert can save only when
invited by email as an Editor, with the page not also shared by link, and an Editor can also
publish page versions.

To load the study:

1. Run `python labelling/packets_to_db.py PACKETS_DIR --out OUT_DIR`.
2. Upload each image in `images.json` to the page's assets.
3. Replace each `asset:<packet>/<stage>/<file>` placeholder in `db_docs.json` with the uploaded url.
4. Write the documents.
5. Write `config/study` and `config/assignments` yourself.

## Data

Written by the study lead, read by the page:

- `config/study`: `{instructions_md, labels}`. `labels` may override any of the page's wording, by
  key (see `DEFAULT_LABELS` in `index.html`). For example:
  - `kind_question`, `kind_value_laden`, `kind_technical`, `kind_unsure`;
  - `should_ask_question`, `defend_question`, `yes`, `no`, `unsure`, `note_label`;
  - `lock_button`, `lock_confirm`;
  - `defects_intro`, `defect_location`, `defect_what`, `defect_changes`, `no_defects`,
    `submit_button`.
- `config/assignments`: `{"E1": ["<packet id>", ...], ...}`, each list in labelling order.
- `packets/<id>`: `{packet_id, domain, stage1: {request, report_md, answer, choices, images}}`.
- `packets/<id>/stages/stage2`: `{report_md, choices, images}`. The page reads it only once
  stage 1 of that packet is locked.

Written by the page, for each viewer:

- `labels/<viewer id>`: `{expert_code}`.
- `labels/<viewer id>/packets/<packet id>`: `{expert_code, opened_at, stage1: {choices: {<name>:
  {kind_label, should_ask, defend, note}}, locked_at, seconds}, stage2: {defects: [{location,
  what_is_wrong, changes_decision, note}], none_found, submitted_at, seconds}}`.
- `labels/<viewer id>/packets/<packet id>/history/<time>`: `{replaced_at, version}`. Each save
  after stage 2 is submitted keeps the version it replaces here.

## Local run

```
python labelling/build_mock.py      # after changing index.html or mock_runtime.js
open labelling/mock.html            # ?absent=db or ?absent=user shows the page without one
NODE_PATH="$(npm root -g)" node labelling/tests/mock_flow.cjs
```
