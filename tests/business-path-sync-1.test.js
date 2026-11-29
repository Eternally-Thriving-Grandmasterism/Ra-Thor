/* BUSINESS-PATH-SYNC-1: self-serve commercial licence copy on the Plans page
 * replaces “no instant license key” / no-self-serve claims on employ, briefing,
 * and pilot. Legal Mate line is verbatim.
 * Contact: info@Rathor.ai
 */
'use strict';
var fs = require('fs');
var path = require('path');
var assert = require('assert');
var root = path.join(__dirname, '..');
function read(rel) { return fs.readFileSync(path.join(root, rel), 'utf8'); }
function plain(s) {
  return s
    .replace(/<[^>]+>/g, '')
    .replace(/\[(https:\/\/rathor\.ai\/plans\.html)\]\([^)]+\)/g, '$1');
}

var LINE = 'Small organisations can buy a self-serve 12-month commercial licence on the Plans page: https://rathor.ai/plans.html. No license key is sent; the terms of sale are the licence.';
var CHANGED = [
  'employ.html',
  'briefing.html',
  'pilot.html',
  'docs/PUBLIC_EMPLOY_BRIEFING.md',
  'docs/EMPLOY_BOT_TEAM.md',
  'i18n/en.js'
];
CHANGED.forEach(function (rel) {
  var text = plain(read(rel));
  assert(text.indexOf(LINE) !== -1, rel + ' must carry the Legal Mate self-serve line verbatim');
});

['employ.html', 'briefing.html', 'pilot.html'].forEach(function (rel) {
  var t = read(rel);
  assert(!/no instant license key/i.test(t), rel + ' must not keep “no instant license key”');
  assert(t.indexOf('href="/plans.html"') !== -1, rel + ' must link the Plans URL to /plans.html');
  assert(t.indexOf('https://rathor.ai/plans.html') !== -1, rel + ' must keep the Plans URL visible verbatim');
});

assert(read('i18n/en.js').indexOf('There is no instant license key. Self-serve checkout is on the licence page.') !== -1,
  'en.js contactInquiryLead stays as pinned for contact.html');

var PUBLIC_ROOT = fs.readdirSync(root).filter(function (f) { return /\.html$/.test(f); });
/* contact.html is pinned by license-form-lock / licence-self-serve-lock to keep
 * “There is no instant license key. Self-serve checkout is on the licence page.”
 * Other remaining public hits are listed in the PR, not fixed in this card. */
var ALLOWED = {
  'contact.html': 1
};
PUBLIC_ROOT.forEach(function (f) {
  if (ALLOWED[f]) return;
  var t = read(f);
  assert(!/no instant license key/i.test(t), f + ' still says “no instant license key”');
});

console.log('business-path-sync-1: Legal Mate line pinned on ' + CHANGED.length + ' files; no “no instant license key” on changed public pages');
