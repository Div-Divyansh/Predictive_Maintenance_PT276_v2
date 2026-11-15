const fs = require('fs');
const path = require('path');
const ts = require('typescript');

const rootDir = __dirname;
const distDir = path.join(rootDir, 'dist');
if (!fs.existsSync(distDir)) {
  fs.mkdirSync(distDir, { recursive: true });
}

console.log('Building frontend with TypeScript compiler...');

// 1. Transpile App.tsx
const appTsx = fs.readFileSync(path.join(rootDir, 'src', 'App.tsx'), 'utf8');
const appJs = ts.transpileModule(appTsx, {
  compilerOptions: {
    target: ts.ScriptTarget.ES2022,
    jsx: ts.JsxEmit.React,
    module: ts.ModuleKind.ESNext,
  },
});
fs.writeFileSync(path.join(distDir, 'App.js'), appJs.outputText);
console.log('Transpiled App.js (' + appJs.outputText.length + ' bytes)');

// 2. Transpile main.tsx
const mainJs = `import React from 'react';
import { createRoot } from 'react-dom/client';
import App from './App.js';

const rootEl = document.getElementById('root');
if (rootEl) {
  createRoot(rootEl).render(React.createElement(App, null));
}
`;
fs.writeFileSync(path.join(distDir, 'main.js'), mainJs);
console.log('Wrote main.js');

// 3. Copy index.css
const css = fs.readFileSync(path.join(rootDir, 'src', 'index.css'), 'utf8');
fs.writeFileSync(path.join(distDir, 'index.css'), css);
console.log('Wrote index.css');

// 4. Create index.html
const html = `<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Data Centre Predictive Maintenance Monitor — PT276</title>
    <meta name="description" content="Predictive Maintenance System for Data Centre Servers (Project ID: PT276, School of CSE, IILM University)." />
    <link rel="preconnect" href="https://fonts.googleapis.com" />
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
    <script src="https://cdn.tailwindcss.com"></script>
    <link rel="stylesheet" href="/index.css" />
    <script type="importmap">
    {
      "imports": {
        "react": "https://esm.sh/react@18.3.1",
        "react-dom": "https://esm.sh/react-dom@18.3.1",
        "react-dom/client": "https://esm.sh/react-dom@18.3.1/client",
        "lucide-react": "https://esm.sh/lucide-react@0.475.0?deps=react@18.3.1"
      }
    }
    </script>
  </head>
  <body class="bg-[#F8FAFC] text-[#0F172A] antialiased selection:bg-[#DBEAFE] selection:text-[#1E3A8A]">
    <div id="root"></div>
    <script type="module" src="/main.js"></script>
  </body>
</html>
`;
fs.writeFileSync(path.join(distDir, 'index.html'), html);
console.log('Wrote index.html');
console.log('Build completed successfully!');
