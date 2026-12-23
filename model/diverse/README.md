# Local dialogue and Python replay pool

Use **local/diverse03** for the checked subset. The two builders only prepare data.
Run from the repository root with the existing Python 3.11+ environment, tokenizers,
PyArrow and historical work files. No download, example execution or training occurs.
Choose unused names under the ignored local directory. Omit `--prepare` for preflight.

```sh
PY=../../work/bench/env/bin/python
"$PY" -B model/diverse/prepare.py --work ../../work --name replay_parent --prepare
"$PY" -B model/diverse/audit_code.py --work ../../work --data local/replay_parent
"$PY" -B model/diverse/checked.py --work ../../work --parent local/replay_parent --name replay_checked --prepare
DIVERSE_DATA=local/replay_checked "$PY" -B -m unittest discover -s model/diverse -v
shasum -a 256 local/replay_checked/manifest.json
```

The intermediate manifest must match `77663111252eb6c47c114ab92def996077ab6bd3ec41f12f60225839b3d5f6bc`.
The checked manifest on this machine was `c71eccab50337f1a7769450dcadf26f60e7c1f444281f0988f8e19b4fccb39aa`.
Each directory contains train.jsonl, dev.jsonl and manifest.json with input/output
hashes and counts. Rows retain the v2.4 train24.read fields, all_turns where provided,
both counterfactual alternatives per pair group and source metadata, with origin and
one-based line added. Maximum length is 256 IDs including role markers and EOS.

| Source | Train | Dev |
| --- | ---: | ---: |
| human | 1200 | 77 |
| everyday | 1200 | 48 |
| dialogue | 1200 | 16 |
| code | 736 | 29 |
| authored | 68 | 17 |
| paired | 142 | 96 |

Groups and normalized final questions are disjoint across splits. NFKC, case folding
and whitespace normalization preserve punctuation. All original lang19/22/24 dev
groups are blocked, including omitted rows. For Everyday, generic opening exchanges
often repeat, so only the last question is compared. Other sources compare all user
turns. Contexts are unique by exact token prefix. One row per group is preferred,
except paired groups require both rows. Multi-turn records get priority before a
deterministic hash ordering. Semantic duplicates remain possible.

## Evidence and limitations

* Lang22 contains OpenAssistant 1/2, SmolTalk everyday-conversations, UltraChat
  200K, earlier BigCode self-oss-instruct and authored rows. Lang24 supplies paired
  and curated rows. Local source metadata records Apache-2.0 for OpenAssistant,
  ODC-By for BigCode and an MIT tag for UltraChat. Verify applicable terms including
  SmolTalk and attribution before sharing. No dataset is bundled here.
* Lang19 had 9,669 Python groups, 796 shared with lang22's 801. The intermediate
  pool added 160 previously seen single-return functions after structural checks.
  Static matching against SmolTalk found 58 original prompts containing assert,
  20 with direct literal equality checks and 21 shortened prompts ending in a
  colon. Some lost required details. All 160 are removed in the checked subset.
* Each retained Python row matches a lang20 record by source hash and exact turns
  with at least one previously recorded restricted assertion. Tests may be incomplete
  or incorrect. No supplied Python was run here. Syntax and lexical screens cannot
  establish correctness, privacy or safety. Treat all examples as untrusted.
* Everyday dev uses 48 groups reserved from prior training. Other data also has
  historical exposure. Use these splits for replay diagnostics only. They cannot
  support claims about unseen generalization.
