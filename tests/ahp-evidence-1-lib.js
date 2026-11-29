/* AHP-EVIDENCE-1: pure, deterministic claim-support classifier.
 * No I/O, no network, no model. Given a context string and a claim string,
 * returns Pass, Flag, or Refuse under the lexical-support rule documented
 * in docs/AHP-EVIDENCE.md.
 * Contact: info@Rathor.ai */
'use strict';

var PASS = 'Pass';
var FLAG = 'Flag';
var REFUSE = 'Refuse';

/* Closed, documented stopword list. Only these tokens are ignored. */
var STOPWORDS = {
  a: 1,
  an: 1,
  the: 1,
  and: 1,
  or: 1,
  but: 1,
  is: 1,
  are: 1,
  was: 1,
  were: 1,
  be: 1,
  been: 1,
  being: 1,
  of: 1,
  in: 1,
  on: 1,
  at: 1,
  to: 1,
  for: 1,
  from: 1,
  with: 1,
  by: 1,
  as: 1,
  it: 1,
  its: 1,
  this: 1,
  that: 1,
  these: 1,
  those: 1,
  has: 1,
  have: 1,
  had: 1,
  do: 1,
  does: 1,
  did: 1,
};

function contentTokens(text) {
  var lower = String(text == null ? '' : text).toLowerCase();
  var raw = lower.match(/[a-z0-9]+/g) || [];
  var seen = Object.create(null);
  var out = [];
  raw.forEach(function (w) {
    if (STOPWORDS[w] || seen[w]) return;
    seen[w] = 1;
    out.push(w);
  });
  return out;
}

function classify(context, claim) {
  var contextSet = Object.create(null);
  contentTokens(context).forEach(function (w) {
    contextSet[w] = 1;
  });
  var claimTokens = contentTokens(claim);
  if (claimTokens.length === 0) return REFUSE;

  var overlap = 0;
  claimTokens.forEach(function (w) {
    if (contextSet[w]) overlap += 1;
  });

  if (overlap === claimTokens.length) return PASS;
  if (overlap === 0) return REFUSE;
  return FLAG;
}

module.exports = {
  classify: classify,
  contentTokens: contentTokens,
  STOPWORDS: STOPWORDS,
  PASS: PASS,
  FLAG: FLAG,
  REFUSE: REFUSE,
};
