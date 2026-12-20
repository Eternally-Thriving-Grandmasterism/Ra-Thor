/* rathor-mcp-stdio-1: CI entry point. Runs the zero-dependency suite in tools/rathor-mcp/test.js. */
'use strict';
var path = require('path');
var cp = require('child_process');
var suite = path.join(__dirname, '..', 'tools', 'rathor-mcp', 'test.js');
var r = cp.spawnSync(process.execPath, [suite], { stdio: 'inherit' });
process.exit(r.status === null ? 1 : r.status);
