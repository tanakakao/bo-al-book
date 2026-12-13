'use strict';

const fs = require('node:fs');
const path = require('node:path');
const katex = require(path.join(path.resolve(process.argv[2]), 'dist', 'katex.js'));
const expressions = JSON.parse(fs.readFileSync(0, 'utf8'));
const html = expressions.map(([displayMode, tex]) => {
  try {
    return katex.renderToString(tex, {
      displayMode,
      throwOnError: true,
      trust: false,
      strict: 'ignore',
      output: 'htmlAndMathml',
    });
  } catch (error) {
    process.stderr.write(`${error.message}\n${tex}\n`);
    process.exitCode = 1;
    return '';
  }
});
process.stdout.write(JSON.stringify(html));
