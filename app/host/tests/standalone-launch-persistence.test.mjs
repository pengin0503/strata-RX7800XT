// The Serving screen's standalone Glimmer card restores its model and launch settings after reload.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { launchSettings, standaloneLaunchKey, launchKey } from '../src/lib/local-launch.ts';

const card = readFileSync(new URL('../src/components/GlimmerLocalCard.tsx', import.meta.url), 'utf8');

test('standalone launch settings validate restored model paths without accepting arbitrary strings', () => {
  assert.equal(standaloneLaunchKey, 'strata.local.launch.v1:standalone');
  const saved = launchSettings(JSON.stringify({
    modelPath: '/mnt/win-k-models/Muse-Glimmer-1.5-30B-IQ3_S.gguf', single: 32768, gpu2: 'off', dflash2: false,
  }));
  assert.equal(saved.modelPath, '/mnt/win-k-models/Muse-Glimmer-1.5-30B-IQ3_S.gguf');
  assert.equal(saved.contexts.single, 32768);
  assert.equal(saved.gpu2, 'off');
  assert.equal(saved.dflash2, false);
  assert.equal(launchSettings(JSON.stringify({ modelPath: '../evil\0path' })).modelPath, '');
  assert.equal(launchSettings(JSON.stringify({ modelPath: 42 })).modelPath, '');
  assert.equal(launchSettings('{bad json').modelPath, '');
  assert.notEqual(standaloneLaunchKey, launchKey('/a/b.gguf', 'kfd'));
});

test('standalone card restores and persists its own launch key and model path', () => {
  assert.match(card, /safeLocalStorageGet\(\s*selected \? launchKey\(selected\.path, selected\.engine\) : standaloneLaunchKey\)\)/);
  assert.match(card, /useState\(selected \? '' : saved\.modelPath\)/);
  assert.match(card, /saved\.modelPath && models\.some\(m => m\.path === saved\.modelPath\)/);
  assert.match(card, /safeLocalStorageSet\(standaloneLaunchKey, JSON\.stringify\(\{\s*modelPath: effectiveModelPath/);
  assert.match(card, /if \(selected\) \{\s*safeLocalStorageSet\(lastModelKey, effectiveModelPath\);/);
});
