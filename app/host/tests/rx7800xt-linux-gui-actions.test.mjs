import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  TTM_MODPROBE_PATH,
  TTM_SYSFS_PATH,
  AUTOSTART_DESKTOP_FILENAME,
  LAUNCH_SCRIPT_RELATIVE_PATH,
  buildTtmFixScript,
  runGuiFixTtm,
  runNativePicker,
  buildAutostartDesktopEntry,
  getAutostartStatus,
  setAutostartEnabled,
  openFolderInFileManager,
} from '../server/rx7800xt/linux-gui-actions.mjs';

function makeExitError(code, message = `exit ${code}`) {
  const err = new Error(message);
  err.code = code;
  return err;
}

function createTempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

// --- buildTtmFixScript ---

test('buildTtmFixScript computes 85% pages_limit for 32 GiB RAM and targets only RX7800XT modprobe/sysfs', () => {
  const totalRamBytes = 32 * 1024 ** 3; // 32 GiB
  const expectedPages = Math.floor((totalRamBytes * 0.85) / 4096);
  const plan = buildTtmFixScript({ totalRamBytes });

  assert.equal(plan.totalRamBytes, totalRamBytes);
  assert.equal(plan.pagesLimit, expectedPages);
  assert.equal(plan.ttmCapGiB, 27.2);
  assert.equal(plan.modprobePath, TTM_MODPROBE_PATH);
  assert.equal(plan.sysfsPath, TTM_SYSFS_PATH);
  assert.match(plan.modprobeContent, new RegExp(`options ttm pages_limit=${expectedPages}`));
  assert.match(plan.script, /mktemp \/etc\/modprobe\.d\/\.amdgpu-ttm-rx7800xt\.conf\.XXXXXX/);
  assert.match(plan.script, new RegExp(`mv -f "\\$tmp_file" '${TTM_MODPROBE_PATH}'`));
  assert.match(plan.script, new RegExp(TTM_SYSFS_PATH));
  assert.match(plan.script, /\|\| true/);
  assert.ok(!plan.script.includes('/etc/modprobe.d/amdgpu.conf'));
});

test('buildTtmFixScript computes 85% pages_limit for 64 GiB RAM and rejects invalid totalRamBytes', () => {
  const totalRamBytes = 64 * 1024 ** 3;
  const plan = buildTtmFixScript({ totalRamBytes });
  assert.equal(plan.pagesLimit, Math.floor((totalRamBytes * 0.85) / 4096));
  assert.equal(plan.ttmCapGiB, 54.4);

  assert.throws(() => buildTtmFixScript({ totalRamBytes: 0 }), RangeError);
  assert.throws(() => buildTtmFixScript({ totalRamBytes: -1024 }), RangeError);
  assert.throws(() => buildTtmFixScript({ totalRamBytes: Number.NaN }), RangeError);
});

// --- runGuiFixTtm ---

test('runGuiFixTtm dryRun returns plan without invoking pkexec', async () => {
  let called = false;
  const result = await runGuiFixTtm({
    totalRamBytes: 32 * 1024 ** 3,
    dryRun: true,
    execFileImpl: () => { called = true; },
  });

  assert.equal(called, false);
  assert.equal(result.ok, true);
  assert.equal(result.applied, false);
  assert.equal(result.dryRun, true);
  assert.equal(result.rebootRecommended, true);
  assert.equal(result.ttmCapGiB, 27.2);
  assert.equal(result.pagesLimit, Math.floor((32 * 1024 ** 3 * 0.85) / 4096));
  assert.match(result.messageJa, /ドライラン/);
});

test('runGuiFixTtm invokes pkexec with shell: false and reports success', async () => {
  let captured = null;
  const result = await runGuiFixTtm({
    totalRamBytes: 32 * 1024 ** 3,
    execFileImpl: (file, args, opts, cb) => {
      captured = { file, args, opts };
      cb(null, '', '');
    },
  });

  assert.ok(captured);
  assert.equal(captured.file, 'pkexec');
  assert.equal(captured.args[0], '/bin/sh');
  assert.equal(captured.args[1], '-c');
  assert.equal(captured.opts.shell, false);
  assert.equal(result.ok, true);
  assert.equal(result.applied, true);
  assert.equal(result.dryRun, false);
  assert.equal(result.rebootRecommended, true);
  assert.match(result.messageJa, /再起動を推奨/);
});

test('runGuiFixTtm handles user cancel (exit 126 and 127) with friendly Japanese message', async () => {
  for (const code of [126, 127]) {
    const result = await runGuiFixTtm({
      totalRamBytes: 32 * 1024 ** 3,
      execFileImpl: (_file, _args, _opts, cb) => {
        cb(makeExitError(code), '', '');
      },
    });
    assert.equal(result.ok, false);
    assert.equal(result.applied, false);
    assert.equal(result.canceled, true);
    assert.equal(result.rebootRecommended, false);
    assert.ok(result.messageJa.includes('キャンセルされました'));
  }
});

test('runGuiFixTtm handles missing pkexec (ENOENT) gracefully', async () => {
  const result = await runGuiFixTtm({
    totalRamBytes: 32 * 1024 ** 3,
    execFileImpl: (_file, _args, _opts, cb) => {
      cb(makeExitError('ENOENT', 'spawn pkexec ENOENT'), '', '');
    },
  });
  assert.equal(result.ok, false);
  assert.equal(result.applied, false);
  assert.equal(result.canceled, false);
  assert.match(result.messageJa, /pkexec/);
});

// --- runNativePicker ---

test('runNativePicker uses zenity --directory for folder mode with shell: false', async () => {
  let captured = null;
  const result = await runNativePicker({
    mode: 'folder',
    title: 'モデルフォルダを選択',
    initialDir: '/home/user/models',
    execFileImpl: (file, args, opts, cb) => {
      captured = { file, args, opts };
      cb(null, '/home/user/models/rx7800xt\n', '');
    },
  });

  assert.equal(captured.file, 'zenity');
  assert.equal(captured.opts.shell, false);
  assert.deepEqual(captured.args, [
    '--file-selection',
    '--directory',
    '--title',
    'モデルフォルダを選択',
    '--filename',
    '/home/user/models/',
  ]);
  assert.equal(result.ok, true);
  assert.equal(result.canceled, false);
  assert.equal(result.path, '/home/user/models/rx7800xt');
});

test('runNativePicker uses zenity --file-filter for file mode', async () => {
  let captured = null;
  const result = await runNativePicker({
    mode: 'file',
    title: 'モデルファイルを選択',
    initialDir: '/home/user/models',
    filters: ['Model files | *.mix1 *.gguf *.strata', 'All files | *'],
    execFileImpl: (file, args, opts, cb) => {
      captured = { file, args, opts };
      cb(null, '/home/user/models/NemoChonk.mix1\n', '');
    },
  });

  assert.equal(captured.file, 'zenity');
  assert.equal(captured.opts.shell, false);
  assert.deepEqual(captured.args, [
    '--file-selection',
    '--title',
    'モデルファイルを選択',
    '--filename',
    '/home/user/models',
    '--file-filter',
    'Model files | *.mix1 *.gguf *.strata',
    '--file-filter',
    'All files | *',
  ]);
  assert.equal(result.ok, true);
  assert.equal(result.canceled, false);
  assert.equal(result.path, '/home/user/models/NemoChonk.mix1');
});

test('runNativePicker returns canceled: true when zenity exits with 1', async () => {
  const result = await runNativePicker({
    mode: 'folder',
    execFileImpl: (_file, _args, _opts, cb) => {
      cb(makeExitError(1), '', '');
    },
  });
  assert.equal(result.ok, true);
  assert.equal(result.canceled, true);
  assert.equal(result.path, null);
  assert.ok(result.messageJa.includes('キャンセルされました'));
});

test('runNativePicker falls back to kdialog when zenity is ENOENT (folder & file)', async () => {
  const calls = [];
  const folderRes = await runNativePicker({
    mode: 'folder',
    title: 'Select Folder',
    initialDir: '/tmp/models',
    execFileImpl: (file, args, opts, cb) => {
      calls.push({ file, args, opts });
      if (file === 'zenity') {
        cb(makeExitError('ENOENT'), '', '');
        return;
      }
      cb(null, '/tmp/models/sub\n', '');
    },
  });

  assert.equal(calls.length, 2);
  assert.equal(calls[0].file, 'zenity');
  assert.equal(calls[1].file, 'kdialog');
  assert.equal(calls[1].opts.shell, false);
  assert.deepEqual(calls[1].args, ['--title', 'Select Folder', '--getexistingdirectory', '/tmp/models']);
  assert.equal(folderRes.ok, true);
  assert.equal(folderRes.canceled, false);
  assert.equal(folderRes.path, '/tmp/models/sub');

  const fileCalls = [];
  const fileRes = await runNativePicker({
    mode: 'file',
    initialDir: '/tmp/models',
    filters: ['Model | *.mix1 *.gguf'],
    execFileImpl: (file, args, opts, cb) => {
      fileCalls.push({ file, args, opts });
      if (file === 'zenity') {
        cb(makeExitError('ENOENT'), '', '');
        return;
      }
      cb(null, '/tmp/models/a.gguf\n', '');
    },
  });

  assert.equal(fileCalls[1].file, 'kdialog');
  assert.deepEqual(fileCalls[1].args, ['--getopenfilename', '/tmp/models', 'Model (*.mix1 *.gguf)']);
  assert.equal(fileRes.ok, true);
  assert.equal(fileRes.path, '/tmp/models/a.gguf');
});

test('runNativePicker handles both zenity and kdialog missing (ENOENT) and kdialog cancel', async () => {
  const cancelRes = await runNativePicker({
    mode: 'file',
    execFileImpl: (file, _args, _opts, cb) => {
      cb(makeExitError(file === 'zenity' ? 'ENOENT' : 1), '', '');
    },
  });
  assert.equal(cancelRes.ok, true);
  assert.equal(cancelRes.canceled, true);
  assert.equal(cancelRes.path, null);

  const missingRes = await runNativePicker({
    mode: 'folder',
    execFileImpl: (_file, _args, _opts, cb) => {
      cb(makeExitError('ENOENT'), '', '');
    },
  });
  assert.equal(missingRes.ok, false);
  assert.equal(missingRes.canceled, false);
  assert.equal(missingRes.path, null);
  assert.match(missingRes.messageJa, /zenity/);
  assert.match(missingRes.messageJa, /kdialog/);
});

test('runNativePicker rejects invalid mode', async () => {
  const res = await runNativePicker({ mode: 'invalid' });
  assert.equal(res.ok, false);
  assert.equal(res.path, null);
});

// --- Autostart ---

test('getAutostartStatus and setAutostartEnabled create, read, and delete .desktop file', () => {
  const tmpHome = createTempDir('strata-gui-autostart-');
  const workspaceRoot = '/opt/my strata workspace';
  const expectedPath = path.join(tmpHome, '.config', 'autostart', AUTOSTART_DESKTOP_FILENAME);

  try {
    const initial = getAutostartStatus({ homeDir: tmpHome });
    assert.equal(initial.ok, true);
    assert.equal(initial.enabled, false);
    assert.equal(initial.exists, false);
    assert.equal(initial.desktopPath, expectedPath);

    const enabledRes = setAutostartEnabled({
      enabled: true,
      workspaceRoot,
      homeDir: tmpHome,
    });
    assert.equal(enabledRes.ok, true);
    assert.equal(enabledRes.enabled, true);
    assert.equal(enabledRes.changed, true);
    assert.equal(enabledRes.desktopPath, expectedPath);

    const afterEnable = getAutostartStatus({ homeDir: tmpHome });
    assert.equal(afterEnable.ok, true);
    assert.equal(afterEnable.enabled, true);
    assert.equal(afterEnable.exists, true);
    assert.ok(afterEnable.execLine.includes('STRATA_KV_FP8=0'));
    assert.ok(afterEnable.execLine.includes(LAUNCH_SCRIPT_RELATIVE_PATH));
    assert.ok(afterEnable.content.includes('X-GNOME-Autostart-enabled=true'));
    assert.equal(
      afterEnable.content,
      buildAutostartDesktopEntry({ workspaceRoot }),
    );

    const disabledRes = setAutostartEnabled({ enabled: false, homeDir: tmpHome });
    assert.equal(disabledRes.ok, true);
    assert.equal(disabledRes.enabled, false);
    assert.equal(disabledRes.changed, true);
    assert.equal(fs.existsSync(expectedPath), false);

    // Idempotent disable when already removed
    const disabledAgain = setAutostartEnabled({ enabled: false, homeDir: tmpHome });
    assert.equal(disabledAgain.ok, true);
    assert.equal(disabledAgain.enabled, false);
    assert.equal(disabledAgain.changed, false);
  } finally {
    fs.rmSync(tmpHome, { recursive: true, force: true });
  }
});

test('getAutostartStatus detects X-GNOME-Autostart-enabled=false', () => {
  const tmpHome = createTempDir('strata-gui-autostart-disabled-');
  const dir = path.join(tmpHome, '.config', 'autostart');
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(
    path.join(dir, AUTOSTART_DESKTOP_FILENAME),
    '[Desktop Entry]\nType=Application\nExec=env STRATA_KV_FP8=0 "/x/tools/LAUNCH-TAURI-DESKTOP-LINUX.sh"\nX-GNOME-Autostart-enabled=false\n',
    'utf8',
  );
  try {
    const status = getAutostartStatus({ homeDir: tmpHome });
    assert.equal(status.ok, true);
    assert.equal(status.exists, true);
    assert.equal(status.enabled, false);
  } finally {
    fs.rmSync(tmpHome, { recursive: true, force: true });
  }
});

// --- openFolderInFileManager ---

test('openFolderInFileManager validates directory and spawns xdg-open detached with shell: false', () => {
  const tmpDir = createTempDir('strata-gui-open-');
  const tmpFile = path.join(tmpDir, 'test.txt');
  fs.writeFileSync(tmpFile, 'hello', 'utf8');

  try {
    let spawnCall = null;
    let unrefCalled = false;
    const okRes = openFolderInFileManager({
      targetPath: tmpDir,
      spawnImpl: (cmd, args, opts) => {
        spawnCall = { cmd, args, opts };
        return { unref() { unrefCalled = true; } };
      },
    });
    assert.equal(okRes.ok, true);
    assert.equal(okRes.path, path.resolve(tmpDir));
    assert.deepEqual(spawnCall, {
      cmd: 'xdg-open',
      args: [path.resolve(tmpDir)],
      opts: { detached: true, stdio: 'ignore', shell: false },
    });
    assert.equal(unrefCalled, true);

    const fileRes = openFolderInFileManager({
      targetPath: tmpFile,
      spawnImpl: () => { throw new Error('should not spawn'); },
    });
    assert.equal(fileRes.ok, false);
    assert.equal(fileRes.error, 'not_a_directory');

    const missingRes = openFolderInFileManager({
      targetPath: path.join(tmpDir, 'does-not-exist'),
      spawnImpl: () => { throw new Error('should not spawn'); },
    });
    assert.equal(missingRes.ok, false);
    assert.equal(missingRes.error, 'not_found');

    const emptyRes = openFolderInFileManager({ targetPath: '   ' });
    assert.equal(emptyRes.ok, false);
    assert.equal(emptyRes.error, 'invalid_path');
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
