/** D5: permission-denied models folder stays as an offline notice in Storage and in the Models list. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { isDataFolderOffline, syncDataFolder } from '../server/model-folder.mjs';
import { formatNativeState } from '../server/native-control-health.mjs';
import { dataFolderOfflineNotice, OFFLINE_FOLDER_MESSAGE, OFFLINE_FOLDER_NEXT } from '../src/lib/data-folder-offline.ts';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const denied = code => Object.assign(new Error('permission denied'), { code });
const stateArgs = () => ({
  snapshot: { installed: { data_folder: '/mnt/models' }, catalog: { families: [], contexts: [], recommendation: {} } },
  everRead: true, failedReads: 0, readTries: 4, preferences: { downloadDirectory: '/mnt/models' },
  modelsDirectory: null, diskSpace: () => ({ free: 0, total: 0 }),
  sourceMeta: () => ({ fields: [], responses: false }), instances: new Map(), defaultId: null,
  jobs: new Map(), packaged: true, control: {}, previousEngine: () => null,
});

test('isDataFolderOffline: EACCES/EPERM/EROFS are offline, missing and readable are not', () => {
  const ok = { stat: () => ({}), exists: () => true };
  for (const code of ['EACCES', 'EPERM', 'EROFS']) {
    const io = { stat: () => { throw denied(code); }, exists: () => true };
    assert.equal(isDataFolderOffline('/mnt/models', io), true, code);
    assert.equal(isDataFolderOffline('', io), false, 'no folder');
  }
  assert.equal(isDataFolderOffline('/mnt/models', { stat: () => { throw denied('ENOENT'); }, exists: () => false }), false);
  assert.equal(isDataFolderOffline('/mnt/models', ok), false);
});

test('formatNativeState keeps offline as a state flag without touching settings', () => {
  const offline = formatNativeState({ ...stateArgs(), dataFolderOffline: true });
  assert.equal(offline.dataFolderOffline, true);
  assert.equal(offline.downloadDirectory, '/mnt/models');
  assert.equal(formatNativeState(stateArgs()).dataFolderOffline, false);
});

test('syncDataFolder still reports offline on denial (D5 baseline kept)', () => {
  const io = { stat: () => { throw denied('EACCES'); }, exists: () => true };
  assert.deepEqual(syncDataFolder({
    appFile: '/nonexistent-app.json', terminalFile: '/nonexistent-terminal.json',
    app: { folder: '/mnt/models', at: 1 }, ...io,
  }), { folder: '/mnt/models', from: null, offline: true });
});

test('GUI notice: shown only when the folder is offline, with a plain next step', () => {
  assert.equal(dataFolderOfflineNotice(null), null);
  assert.equal(dataFolderOfflineNotice({ dataFolderOffline: false }), null);
  assert.deepEqual(dataFolderOfflineNotice({ dataFolderOffline: true }), { message: OFFLINE_FOLDER_MESSAGE, next: OFFLINE_FOLDER_NEXT });
  assert.match(OFFLINE_FOLDER_NEXT, /untouched/i);
});

test('both Storage and Models list render the offline notice, and the host computes it in state()', () => {
  const read = p => readFileSync(join(root, p), 'utf8');
  for (const p of ['src/components/ModelsFolderDialog.tsx', 'src/components/NativeModels.tsx']) {
    assert.match(read(p), /dataFolderOfflineNotice/, p);
  }
  assert.match(read('src/lib/native.ts'), /dataFolderOffline\?:boolean/);
  assert.match(read('server/native-control.mjs'), /dataFolderOffline:\s*packaged && isDataFolderOffline\(currentModelsFolder\(\)\)/);
  assert.match(read('server/native-control-health.mjs'), /dataFolderOffline: dataFolderOffline === true/);
});
