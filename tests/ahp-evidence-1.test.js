/* AHP-EVIDENCE-1: deterministic Pass/Flag/Refuse walk over fixed fixtures.
 * No live model, no network. Run with: node tests/ahp-evidence-1.test.js
 * Also discovered by tests/run-node-tests.js (every tests/*.test.js).
 * Contact: info@Rathor.ai */
'use strict';

var fs = require('fs');
var path = require('path');
var ahp = require('./ahp-evidence-1-lib.js');

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

var FIXTURE_DIR = path.join(__dirname, 'fixtures', 'ahp-evidence-1');
var EXPECTED_FILES = [
  'supported-01.json',
  'supported-02.json',
  'unsupported-01.json',
  'unsupported-02.json',
  'irrelevant-01.json',
  'irrelevant-02.json',
];
var EXPECTED_BY_CATEGORY = { supported: 'Pass', unsupported: 'Flag', irrelevant: 'Refuse' };
var LABELS = [ahp.PASS, ahp.FLAG, ahp.REFUSE];

/* Rule self-check: empty claim is Refuse; identical content is Pass. */
assert(ahp.classify('The river Merin is 12 kilometres long.', '') === ahp.REFUSE, 'empty claim must Refuse');
assert(ahp.classify('The river Merin is 12 kilometres long.', 'The river Merin is 12 kilometres long.') === ahp.PASS, 'identical claim must Pass');

var names = fs.readdirSync(FIXTURE_DIR).filter(function (f) { return f.endsWith('.json'); }).sort();
var expectedSorted = EXPECTED_FILES.slice().sort();
assert(names.join('\n') === expectedSorted.join('\n'),
  'fixture set drifted; found [' + names.join(', ') + '] expected [' + expectedSorted.join(', ') + ']');

var counts = { Pass: 0, Flag: 0, Refuse: 0 };
var seenCategory = Object.create(null);

names.forEach(function (file) {
  var rel = 'tests/fixtures/ahp-evidence-1/' + file;
  var raw = fs.readFileSync(path.join(FIXTURE_DIR, file), 'utf8');
  var fx = JSON.parse(raw);
  assert(fx && typeof fx === 'object' && !Array.isArray(fx), rel + ' must be a JSON object');
  assert(typeof fx.id === 'string' && fx.id, rel + ' must have an id');
  assert(Object.prototype.hasOwnProperty.call(EXPECTED_BY_CATEGORY, fx.category),
    rel + ' category must be supported, unsupported, or irrelevant');
  assert(typeof fx.context === 'string' && fx.context, rel + ' must have a context string');
  assert(typeof fx.claim === 'string' && fx.claim, rel + ' must have a claim string');
  assert(LABELS.indexOf(fx.expected) !== -1, rel + ' expected must be Pass, Flag, or Refuse');
  assert(fx.expected === EXPECTED_BY_CATEGORY[fx.category],
    rel + ' expected ' + fx.expected + ' does not match category ' + fx.category);
  assert(path.basename(file, '.json') === fx.id, rel + ' id must match the filename');

  var got = ahp.classify(fx.context, fx.claim);
  assert(got === fx.expected, rel + ' (' + fx.id + '): expected ' + fx.expected + ', got ' + got);
  counts[got] += 1;
  seenCategory[fx.category] = (seenCategory[fx.category] || 0) + 1;
});

assert(seenCategory.supported >= 1 && seenCategory.unsupported >= 1 && seenCategory.irrelevant >= 1,
  'walk must include supported, unsupported, and irrelevant fixtures');

console.log('PASS ahp-evidence-1: ' + names.length + ' fixtures — Pass ' + counts.Pass +
  ', Flag ' + counts.Flag + ', Refuse ' + counts.Refuse);
