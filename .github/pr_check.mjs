#!/usr/bin/env node
// Validate a MindReport pull-request description without external dependencies.
// Usage: node .github/pr_check.mjs --body body.md --head "$(git rev-parse HEAD)"

import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const HEADINGS = [
  'Summary',
  'What changed',
  'Effect on results',
  'Screenshots',
  'Checks',
  'Decisions needed',
  'Limits and out of scope',
  'Review guide',
];

const ALLOWED = {
  pr_standard: new Set(['1']),
  type: new Set(['feature', 'fix', 'research', 'docs', 'ci']),
  risk: new Set(['normal', 'low', 'client-output']),
  changes_results: new Set(['yes', 'no']),
  state: new Set(['ready', 'hold']),
};
const FIELDS = [...Object.keys(ALLOWED), 'tested_sha', 'depends_on', 'decisions_open'];
const SECTION_LABELS = {
  Checks: ['Environment', 'Not run'],
  'Review guide': ['Pre-PR review', 'Written by'],
};
const CODE_OR_COMMENT = /(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]*`|<!--[\s\S]*?(?:-->|$))/g;
const FENCE = /(```[\s\S]*?```|~~~[\s\S]*?~~~)/g;
const PINNED_IMAGE = /^(?:https:\/\/github\.com\/[^/]+\/[^/]+\/(?:blob|raw)\/[0-9a-f]{40}\/|https:\/\/raw\.githubusercontent\.com\/[^/]+\/[^/]+\/[0-9a-f]{40}\/|https:\/\/github\.com\/user-attachments\/assets\/)/i;

function normalize(text) {
  return text.replace(/\r\n?/g, '\n');
}

// Remove HTML comments, but leave comments written inside code samples alone.
function stripComments(text) {
  let unclosed = false;
  const cleaned = text.replace(CODE_OR_COMMENT, (match) => {
    if (!match.startsWith('<!--')) return match;
    if (!match.endsWith('-->')) unclosed = true;
    return '';
  });
  return { text: cleaned, unclosed };
}

function maskCode(text) {
  return text.replace(FENCE, (match) => match.replace(/[^\n]/g, ' '));
}

function splitRow(line) {
  return line
    .trim()
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split(/(?<!\\)\|/)
    .map((cell) => cell.trim());
}

function isDivider(line) {
  const value = line.trim();
  return value.startsWith('|') && value.includes('-') && /^[|:\s-]+$/.test(value);
}

export function tableRows(section = '') {
  const rows = [];
  let inTable = false;
  for (const line of section.split('\n')) {
    if (!line.trim().startsWith('|')) {
      if (inTable) break;
      continue;
    }
    if (isDivider(line)) {
      inTable = true;
      continue;
    }
    if (inTable) rows.push(splitRow(line));
  }
  return rows;
}

function prose(section = '') {
  return section
    .split('\n')
    .filter((line) => line.trim() && !line.trim().startsWith('|'))
    .map((line) => line.trim())
    .filter((line) => !/^\d+[.)]$/.test(line) && !/^[-*+]$/.test(line))
    .join('\n');
}

function saysNone(text) {
  return /\W*(?:none\b(?! of\b)|n\/a\b|no (?:open )?decisions)/i.test(text.trim());
}

function labelText(section, label) {
  const labels = Object.values(SECTION_LABELS).flat();
  const alternatives = labels.map((name) => name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|');
  const pattern = new RegExp(
    `^\\s*${label.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(?:\\s*\\([^)]*\\))?\\s*:?\\s*(.*?)(?=^\\s*(?:${alternatives})\\b|\\s*$)`,
    'ims',
  );
  const match = section.match(pattern);
  return match ? match[1].replace(/\W/g, '') : '';
}

function parseStatus(block) {
  const fields = {};
  const errors = [];
  for (const line of block.split('\n')) {
    const colon = line.indexOf(':');
    if (colon < 0) continue;
    const key = line.slice(0, colon).trim();
    if (!FIELDS.includes(key)) continue;
    if (Object.hasOwn(fields, key)) errors.push(`Status block: ${key} appears twice.`);
    let value = line.slice(colon + 1).trim();
    // A # followed by a number is a PR reference, not a YAML comment.
    value = value.replace(/(^|\s)#(?!\d).*$/g, '$1').trim().replace(/^["']|["']$/g, '').toLowerCase();
    fields[key] = value;
  }
  for (const name of FIELDS) {
    if (!fields[name]) {
      const hint = name === 'depends_on' ? ' on one line, such as [39, 40] or []' : '';
      errors.push(`Status block: ${name} is missing or empty. Write it${hint}.`);
    } else if (ALLOWED[name] && !ALLOWED[name].has(fields[name])) {
      errors.push(`Status block: ${name} is '${fields[name]}'; use one of ${[...ALLOWED[name]].join(', ')}.`);
    }
  }
  const number = String.raw`["']?#?\d+["']?`;
  if (fields.depends_on && !new RegExp(String.raw`^\[\s*(?:${number}(?:\s*,\s*${number})*)?\s*\](?:\s+#.*)?$`).test(fields.depends_on)) {
    errors.push('Status block: depends_on must be a list of PR numbers, such as [39, 40], or [].');
  }
  if (fields.tested_sha && !/^[0-9a-f]{7,40}$/.test(fields.tested_sha)) {
    errors.push('Status block: tested_sha must be a commit hash of 7 to 40 characters.');
  }
  return { fields, errors };
}

function checkSections(fields, parts) {
  const errors = [];
  for (const name of HEADINGS) {
    if (!(name in parts)) continue;
    const section = parts[name];
    const text = prose(section);
    const table = tableRows(section);
    let bare = text;
    for (const label of [...(SECTION_LABELS[name] || []), 'What to look at:', 'Closes #']) {
      bare = bare.replace(new RegExp(`^\\s*${label.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}[\\s]*$`, 'gim'), '');
    }
    bare = bare.replace(/^\s*Closes\s+#\s*$/gim, '');
    const hasTableContent = table.some((row) => row.some((cell) => cell));
    if (!hasTableContent && !/\w/.test(bare)) {
      errors.push(`'${name}' is empty.`);
    } else if (!table && /^\W*(?:tbd|todo|tbc)\W*$/i.test(bare)) {
      errors.push(`'${name}' is only a placeholder.`);
    } else if (!table && saysNone(bare)) {
      if (['Summary', 'What changed', 'Checks'].includes(name)) {
        errors.push(`'${name}' can't be 'None'.`);
      } else if (name !== 'Decisions needed' && (bare.match(/\w+/g) || []).length < 2) {
        errors.push(`'${name}' says only 'None'. Say why.`);
      }
    }
    for (const label of SECTION_LABELS[name] || []) {
      if (!labelText(text, label)) errors.push(`'${name}' has no text after '${label}'.`);
    }
  }

  const changed = tableRows(parts['What changed'] || '');
  if (!changed.length || changed.some((row) => row.length < 3 || row.slice(0, 3).some((cell) => !cell))) {
    errors.push("'What changed' needs a table row with Change, Where and Why cells.");
  }

  const checks = tableRows(parts.Checks || '');
  if (!checks.length || checks.some((row) => row.length < 3 || row.slice(0, 3).some((cell) => !cell))) {
    errors.push("'Checks' needs a table row for each claim, with the claim, the command and the result.");
  }

  if (fields.changes_results === 'yes') {
    const effect = tableRows(parts['Effect on results'] || '');
    const complete = effect.filter((row) => row.length >= 3 && row.slice(0, 3).every(Boolean));
    if (!complete.length || complete.length !== effect.length) {
      errors.push("changes_results is yes: 'Effect on results' needs a case, before and after in every row.");
    }
  }

  const shots = parts.Screenshots || '';
  const links = [...shots.matchAll(/!\[[^\]]*\]\(\s*<?([^)\s>]+)/g)].map((match) => match[1]);
  links.push(...[...shots.matchAll(/<img[^>]*?\bsrc=["']([^"'\s]+)/g)].map((match) => match[1]));
  if (links.length) {
    if (tableRows(shots).some((row) => row.some((cell) => !cell))) {
      errors.push("'Screenshots' has a blank cell. Show before and after, or write 'New'.");
    }
    for (const link of links) {
      if (!PINNED_IMAGE.test(link)) errors.push(`Screenshot link is not pinned to a full commit hash: ${link}`);
    }
  } else if (!/no visible change/i.test(shots) && !saysNone(prose(shots))) {
    errors.push("'Screenshots' needs images, or the words 'No visible change'.");
  }

  if ('Decisions needed' in parts) {
    const section = parts['Decisions needed'];
    const listed = new Set();
    for (const line of section.split('\n')) {
      const match = line.match(/^\s*(?:[-*+]\s*)?(?:\[[ xX]\]\s*)?(?:\d+[.)]\s*)?(?:Decision\s+)?(?:\*\*)?(D\d+)\b/i);
      if (match) listed.add(match[1].toUpperCase());
    }
    if (fields.decisions_open && fields.decisions_open !== String(listed.size)) {
      errors.push(`decisions_open is ${fields.decisions_open}, but 'Decisions needed' lists ${listed.size}.`);
    } else if (!listed.size && !saysNone(prose(section))) {
      errors.push("'Decisions needed' must number each one D1, D2, or start with 'None'.");
    }
  }
  return errors;
}

export function checkDescription(body, head) {
  const text = normalize(body);
  const stripped = stripComments(text);
  const errors = stripped.unclosed ? ["A '<!--' comment is never closed, so GitHub hides everything after it."] : [];
  if (errors.length) return errors;
  const clean = stripped.text.trimStart();
  const status = clean.match(/^```ya?ml[ \t]*\n([\s\S]*?)^```[ \t]*$/m);
  if (!status) return ['The description must start with the yaml status block in .github/pull_request_template.md.'];
  const { fields, errors: statusErrors } = parseStatus(status[1]);
  errors.push(...statusErrors);

  const rest = maskCode(clean.slice(status[0].length));
  const pieces = rest.split(/^##[ \t]+(.+?)[ \t]*#*[ \t]*$/m);
  const names = pieces.slice(1).filter((_, index) => index % 2 === 0).map((name) => name.trim());
  const sections = {};
  for (let index = 1; index < pieces.length; index += 2) sections[pieces[index].trim()] = pieces[index + 1] || '';
  for (const name of HEADINGS) if (!names.includes(name)) errors.push(`Heading '## ${name}' is missing.`);
  if (new Set(names).size !== names.length) errors.push('A heading appears more than once.');
  else {
    const requiredOrder = HEADINGS.filter((name) => names.includes(name));
    if (names.join('|') !== requiredOrder.join('|')) errors.push('The headings are out of order.');
  }
  if (/\bCloses #(?!\d)/.test(rest.replace(/`[^`\n]*`/g, ''))) errors.push("'Closes #' has no issue number. Add it or delete the line.");
  if (fields.tested_sha && fields.state !== 'hold' && !head.toLowerCase().startsWith(fields.tested_sha)) {
    errors.push(`tested_sha ${fields.tested_sha} is not the head commit ${head.slice(0, 7)}: rerun the checks and update it.`);
  }
  errors.push(...checkSections(fields, sections));
  return errors;
}

function main(argv) {
  const args = {};
  for (let index = 0; index < argv.length; index += 1) {
    if (argv[index] === '--body' || argv[index] === '--head') args[argv[index].slice(2)] = argv[++index];
    else if (argv[index] === '--help' || argv[index] === '-h') {
      console.log('Usage: node .github/pr_check.mjs --body body.md --head <full-40-character-sha>');
      return 0;
    } else {
      console.error(`Unknown argument: ${argv[index]}`);
      return 2;
    }
  }
  if (!args.body || !args.head) {
    console.error('Give both --body and --head.');
    return 2;
  }
  if (!/^[0-9a-fA-F]{40}$/.test(args.head)) {
    console.error('--head must be the full 40-character commit hash');
    return 2;
  }
  let body;
  try {
    body = readFileSync(args.body, 'utf8');
  } catch (error) {
    console.error(error.message);
    return 2;
  }
  const errors = checkDescription(body, args.head);
  for (const error of errors) console.error(`- ${error}`);
  console.log(errors.length ? `PR standard: ${errors.length} problem(s).` : 'PR standard: passed.');
  return errors.length ? 1 : 0;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  process.exitCode = main(process.argv.slice(2));
}
