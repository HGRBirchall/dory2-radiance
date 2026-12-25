import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import test from 'node:test';

import { checkDescription, HEADINGS } from '../.github/pr_check.mjs';

const HEAD = 'a1b2c3d4'.repeat(5);
const GOOD = `\`\`\`yaml
pr_standard: 1
type: fix
risk: normal
changes_results: no
tested_sha: a1b2c3d
depends_on: []
decisions_open: 0
state: ready
\`\`\`

## Summary
Tracked changes now restore the original branch.

## What changed
| Change | Where | Why |
|---|---|---|
| Restore atomic snapshots | src/track.js | Prevent older snapshots overwriting newer work |

## Effect on results
None: the reference case gives identical output.

## Screenshots
No visible change.

## Checks
| Claim | Command or steps | Result |
|---|---|---|
| Regression suite | \`npm test\` | 281 checks passed |

Environment: Windows, Node.js 24
Not run, and why: desktop Word save/reopen validation

## Decisions needed
None: no open decisions.

## Limits and out of scope
Desktop Word validation remains outstanding.

## Review guide
1. src/track.js and src/export.js

Pre-PR review (who or what, rounds, findings still open): one agent, one round, none open
Written by (agent and model, or person): test agent
`;

function problems(body = GOOD, head = HEAD) {
  return checkDescription(body, head);
}

function changed(oldText, newText) {
  assert.ok(GOOD.includes(oldText), `missing fixture text: ${oldText}`);
  return GOOD.replace(oldText, newText);
}

test('accepts a complete description', () => {
  assert.deepEqual(problems(), []);
});

test('rejects the unfilled template in every required section', () => {
  const template = readFileSync(new URL('../.github/pull_request_template.md', import.meta.url), 'utf8');
  const errors = problems(template);
  for (const name of HEADINGS) assert.ok(errors.some((error) => error.includes(`'${name}'`)), name);
});

test('requires a YAML status block and valid fields', () => {
  assert.match(problems(GOOD.replace('```yaml', '```'))[0], /must start with the yaml status block/);
  assert.ok(problems(changed('risk: normal', 'risk: medium')).some((error) => error.includes("risk is 'medium'")));
  assert.ok(problems(changed('depends_on: []', 'depends_on: 1 and 2')).some((error) => error.includes('list of PR numbers')));
  assert.ok(problems(changed('tested_sha: a1b2c3d', 'tested_sha: latest')).some((error) => error.includes('commit hash')));
});

test('requires tested_sha to identify the head unless held', () => {
  assert.ok(problems(changed('tested_sha: a1b2c3d', 'tested_sha: ffffffff')).some((error) => error.includes('not the head commit')));
  assert.deepEqual(problems(changed('state: ready', 'state: hold').replace('tested_sha: a1b2c3d', 'tested_sha: ffffffff')), []);
});

test('requires all headings in order and no duplicates', () => {
  assert.ok(problems(GOOD.replace('## Checks', '## Tests')).some((error) => error.includes("'## Checks' is missing")));
  const swapped = GOOD.replace('## Summary', '## Temporary').replace('## What changed', '## Summary').replace('## Temporary', '## What changed');
  assert.ok(problems(swapped).some((error) => error.includes('out of order')));
  assert.ok(problems(GOOD.replace('## Checks', '## Summary')).some((error) => error.includes('more than once')));
});

test('requires populated change and check tables', () => {
  assert.ok(problems(changed('| Restore atomic snapshots | src/track.js | Prevent older snapshots overwriting newer work |', '|  |  |  |')).some((error) => error.includes("'What changed'")));
  assert.ok(problems(changed('| Regression suite | `npm test` | 281 checks passed |', '|  |  |  |')).some((error) => error.includes("'Checks'")));
});

test('requires before/after evidence when results change', () => {
  const body = changed('changes_results: no', 'changes_results: yes');
  assert.ok(problems(body).some((error) => error.includes('before and after')));
  const withTable = changed('None: the reference case gives identical output.', '| Case | Before | After |\n|---|---|---|\n| Nested move | lost branch | restored branch |');
  assert.deepEqual(problems(changed('changes_results: no', 'changes_results: yes').replace('None: the reference case gives identical output.', '| Case | Before | After |\n|---|---|---|\n| Nested move | lost branch | restored branch |')), []);
  assert.ok(withTable.includes('restored branch'));
});

test('requires screenshot links to be pinned or explicitly unchanged', () => {
  assert.ok(problems(changed('No visible change.', 'To follow')).some((error) => error.includes('needs images')));
  const image = '![Map](https://github.com/o/r/blob/0123456789abcdef0123456789abcdef01234567/a.png)';
  assert.deepEqual(problems(changed('No visible change.', image)), []);
  assert.ok(problems(changed('No visible change.', '![Map](https://github.com/o/r/blob/main/a.png)')).some((error) => error.includes('not pinned')));
});

test('checks decision counts and unclosed comments', () => {
  const decisionBody = changed('decisions_open: 0', 'decisions_open: 1').replace('None: no open decisions.', '- **D1.** Choose a base. Hugh decides.');
  assert.deepEqual(problems(decisionBody), []);
  assert.ok(problems(changed('decisions_open: 0', 'decisions_open: 2').replace('None: no open decisions.', '- **D1.** Choose a base. Hugh decides.')).some((error) => error.includes('lists 1')));
  assert.ok(problems(GOOD.replace('Tracked changes', '<!-- Tracked changes')).some((error) => error.includes('never closed')));
});

test('does not treat comments inside code samples as HTML comments', () => {
  const body = changed('Tracked changes now restore the original branch.', 'Use `<!-- literal -->` in the example.');
  assert.deepEqual(problems(body), []);
});

test('CLI checks a body and rejects a mismatched head', () => {
  const directory = mkdtempSync(join(tmpdir(), 'mindreport-pr-check-'));
  const body = join(directory, 'body.md');
  writeFileSync(body, GOOD, 'utf8');
  const checker = fileURLToPath(new URL('../.github/pr_check.mjs', import.meta.url));
  const good = spawnSync(process.execPath, [checker, '--body', body, '--head', HEAD], { encoding: 'utf8' });
  assert.equal(good.status, 0, good.stderr);
  const bad = spawnSync(process.execPath, [checker, '--body', body, '--head', 'f'.repeat(40)], { encoding: 'utf8' });
  assert.equal(bad.status, 1);
  assert.match(bad.stderr, /not the head commit/);
});
