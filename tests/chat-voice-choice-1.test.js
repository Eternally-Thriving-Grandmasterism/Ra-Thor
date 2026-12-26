/* CHAT-VOICE-CHOICE-1: read-aloud is off by default and only starts when the visitor turns it on.
   British Male (Composed) and British Female (Clear) stay available as a deliberate choice. */
var fs = require('fs');
var path = require('path');
var root = path.join(__dirname, '..');
function assert(cond, msg) { if (!cond) throw new Error(msg); }
var js = fs.readFileSync(path.join(root, 'js/chat.js'), 'utf8');
var html = fs.readFileSync(path.join(root, 'chat.html'), 'utf8');

assert(/const VOICE_DEFAULTS = \{ enabled: false,/.test(js), 'read-aloud default must be off');
assert(js.indexOf('enabled: true, pitch: 1.0') === -1, 'old read-aloud default on must be gone');
assert(js.indexOf("voiceSettings.readAloudChoice === 'on'") !== -1, 'only an explicit on choice enables read-aloud');
assert(js.indexOf("else { voiceSettings.enabled = false; voiceSettings.readAloudChoice = ''; }") !== -1, 'older saved settings load with read-aloud off');
assert(js.indexOf("sender === 'rathor' && persist && voiceSettings.enabled") !== -1, 're-rendered history must not be spoken');

assert(html.indexOf('id="read-aloud-toggle"') !== -1, 'visible read-aloud toggle must exist');
assert(html.indexOf('id="read-aloud-voice"') !== -1, 'visible voice choice must exist');
assert(/<input type="checkbox" id="tts-enabled" class=/.test(html), 'voice panel checkbox must not be checked by default');
var bar = html.slice(html.indexOf('id="read-aloud-voice"'), html.indexOf('</select>', html.indexOf('id="read-aloud-voice"')));
['value="auto"', 'value="en-gb-male"', 'value="en-gb-female"', 'British Male (Composed)', 'British Female (Clear)'].forEach(function (m) {
  assert(bar.indexOf(m) !== -1, 'read-aloud voice choice keeps ' + m);
});
assert(html.indexOf('<option value="en-gb-male">British Male (Composed)</option>') !== -1, 'panel keeps British Male (Composed)');
assert(html.indexOf('<option value="en-gb-female">British Female (Clear)</option>') !== -1, 'panel keeps British Female (Clear)');
assert(html.indexOf('id="voice-test"') !== -1 && html.indexOf('id="voice-name"') !== -1, 'panel keeps Test voice and device voice');

var onend = js.slice(js.indexOf('recognition.onend'), js.indexOf('recognition.onerror'));
assert(onend.indexOf('sendMessage()') === -1, 'voice input must not send automatically');
assert(js.indexOf('function updateEncryptIndicator') !== -1, 'encrypt indicator is updated');

console.log('chat-voice-choice-1 ok');
