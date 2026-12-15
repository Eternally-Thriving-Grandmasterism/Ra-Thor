/* ART-PROVENANCE-1: unit tests for scripts/check-art-provenance.js (no git, no network). Contact: info@Rathor.ai */
'use strict';
var assert = require('assert');
var fs = require('fs');
var os = require('os');
var path = require('path');
var crypto = require('crypto');
var m = require('../scripts/check-art-provenance.js');

var tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'artprov-'));
var f = path.join(tmp, 'a.webp'); fs.writeFileSync(f, 'hello art');
var want = crypto.createHash('sha256').update('hello art').digest('hex');
assert.strictEqual(m.sha256File(f), want, 'streaming sha256 matches');

function doc(extra) {
  var d = { format: m.FORMAT, sealed_manifest: { name: 'example-manifest', sha256: 'a'.repeat(64) }, gate: { verdict: 'PASS', date: '2026-12-15' }, files: [{ path: 'assets/art/a.webp', sha256: want }] };
  Object.keys(extra || {}).forEach(function (k) { d[k] = extra[k]; });
  return d;
}
assert.deepStrictEqual(m.validate(doc(), 'x.json'), [], 'valid doc');
assert.ok(m.validate(doc({ format: 'v0' }), 'x.json').length, 'bad format');
assert.ok(m.validate(doc({ gate: { verdict: 'MAYBE' } }), 'x.json').length, 'bad verdict');
assert.ok(m.validate(doc({ gate: { verdict: 'PASS' } }), 'x.json').length, 'PASS needs a date');
assert.deepStrictEqual(m.validate(doc({ gate: { verdict: 'NOT_RUN' } }), 'x.json'), [], 'NOT_RUN needs no date');
assert.ok(m.validate(doc({ files: [{ path: 'assets/art/a.webp', sha256: 'zz' }] }), 'x.json').length, 'bad sha');
assert.ok(m.validate(doc({ files: [{ path: '../etc/passwd', sha256: want }] }), 'x.json').length, 'path escape');
assert.ok(m.validate(doc({ files: [] }), 'x.json').length, 'empty files');

var idx = m.buildIndex([{ name: 'p.json', json: doc() }]);
var ok = m.checkArt(['assets/art/a.webp'], idx, function () { return want; });
assert.deepStrictEqual(ok.errors, []); assert.strictEqual(ok.checked, 1);
var bad = m.checkArt(['assets/art/a.webp'], idx, function () { return 'f'.repeat(64); });
assert.strictEqual(bad.errors.length, 1, 'mismatch is an error');
var none = m.checkArt(['assets/art/other.webp'], idx, function () { return want; });
assert.deepStrictEqual(none.errors, []); assert.strictEqual(none.warnings.length, 1, 'unlisted file is only a warning');
var failIdx = m.buildIndex([{ name: 'p.json', json: doc({ gate: { verdict: 'FAIL', date: '2026-12-15' } }) }]);
assert.strictEqual(m.checkArt(['assets/art/a.webp'], failIdx, function () { return want; }).errors.length, 1, 'FAIL verdict is an error');
assert.ok(m.isArtPath('icons/icon-192.png') && m.isArtPath('assets/art/a.webp') && !m.isArtPath('icons/README.md') && !m.isArtPath('js/a.png'), 'art roots are assets/ and icons/');
assert.deepStrictEqual(m.validate(doc({ files: [{ path: 'icons/icon-192.png', sha256: want }] }), 'x.json'), [], 'icons/ paths are valid');
assert.ok(m.ART_EXT.test('x.MP4') && !m.ART_EXT.test('x.md') && !m.ART_EXT.test('x.json'));
fs.rmSync(tmp, { recursive: true, force: true });
console.log('art-provenance-1: format validation, streaming sha256, mismatch, unlisted-file warning, FAIL verdict');
