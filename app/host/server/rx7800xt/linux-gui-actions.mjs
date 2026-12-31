/**
 * Linux GUI system actions for Zero-CLI Desktop App (Track 2).
 *
 * Pure Node ESM module with zero external dependencies.
 * Provides graphical polkit elevation (pkexec) for AMDGPU TTM 85% fix,
 * native file/folder pickers (zenity with kdialog fallback),
 * XDG autostart .desktop management, and detached xdg-open folder launching.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFile, spawn } from 'node:child_process';

const PAGE_SIZE_BYTES = 4096;
const GIB_BYTES = 1024 ** 3;
const TTM_RATIO = 0.85;

export const TTM_MODPROBE_PATH = '/etc/modprobe.d/amdgpu-ttm-rx7800xt.conf';
export const TTM_SYSFS_PATH = '/sys/module/ttm/parameters/pages_limit';
export const AUTOSTART_DESKTOP_FILENAME = 'strata-rx7800xt.desktop';
export const LAUNCH_SCRIPT_RELATIVE_PATH = 'tools/LAUNCH-TAURI-DESKTOP-LINUX.sh';

function round2(value) {
  return Number(value.toFixed(2));
}

function escapeDesktopExecArg(arg) {
  // Desktop Entry Specification Exec quoting for arguments containing reserved chars.
  const str = String(arg);
  if(/[\x00-\x1f\x7f]/.test(str))throw new Error('Desktop Exec path contains control characters.');
  const escaped = str.replaceAll("%","%%")
    .replaceAll('\\', '\\\\')
    .replaceAll('"', '\\"')
    .replaceAll('`', '\\`')
    .replaceAll('$', '\\$');
  return `"${escaped}"`;
}

function resolveTotalRamBytes(totalRamBytes) {
  if (totalRamBytes === undefined || totalRamBytes === null) {
    return os.totalmem();
  }
  const n = Number(totalRamBytes);
  if (!Number.isFinite(n) || n <= 0) {
    throw new RangeError('totalRamBytes must be a positive finite number');
  }
  return Math.floor(n);
}

function invokeExecFile(execFileImpl, file, args, options) {
  return new Promise((resolve) => {
    let settled = false;
    const done = (result) => {
      if (settled) return;
      settled = true;
      resolve(result);
    };
    try {
      const maybePromise = execFileImpl(file, args, options, (error, stdout, stderr) => {
        done({
          error: error ?? null,
          stdout: stdout === undefined || stdout === null ? '' : String(stdout),
          stderr: stderr === undefined || stderr === null ? '' : String(stderr),
        });
      });
      if (maybePromise && typeof maybePromise.then === 'function') {
        maybePromise.then(
          (res) => {
            if (res && typeof res === 'object') {
              done({
                error: null,
                stdout: res.stdout !== undefined && res.stdout !== null ? String(res.stdout) : '',
                stderr: res.stderr !== undefined && res.stderr !== null ? String(res.stderr) : '',
              });
            } else {
              done({ error: null, stdout: '', stderr: '' });
            }
          },
          (err) => {
            done({
              error: err ?? new Error('Command failed'),
              stdout: err?.stdout !== undefined ? String(err.stdout) : '',
              stderr: err?.stderr !== undefined ? String(err.stderr) : '',
            });
          },
        );
      }
    } catch (err) {
      done({
        error: err ?? new Error('Command failed to launch'),
        stdout: '',
        stderr: '',
      });
    }
  });
}

/**
 * Compute 85% TTM pages_limit and build safe, idempotent commands for
 * /etc/modprobe.d/amdgpu-ttm-rx7800xt.conf and /sys/module/ttm/parameters/pages_limit.
 */
export function buildTtmFixScript({ totalRamBytes } = {}) {
  const ramBytes = resolveTotalRamBytes(totalRamBytes);
  const pagesLimit = Math.floor((ramBytes * TTM_RATIO) / PAGE_SIZE_BYTES);
  const ttmCapBytes = pagesLimit * PAGE_SIZE_BYTES;
  const ttmCapGiB = round2(ttmCapBytes / GIB_BYTES);

  const modprobeContent = [
    '# Managed by Strata RX 7800 XT Zero-CLI Desktop App (85% system RAM)',
    `options ttm pages_limit=${pagesLimit}`,
    '',
  ].join('\n');

  const commands = [
    'set -eu',
    `tmp_file="$(mktemp /etc/modprobe.d/.amdgpu-ttm-rx7800xt.conf.XXXXXX)"`,
    'trap \'rm -f "$tmp_file"\' EXIT',
    `printf '%s\\n' '# Managed by Strata RX 7800 XT Zero-CLI Desktop App (85% system RAM)' 'options ttm pages_limit=${pagesLimit}' > "$tmp_file"`,
    'chmod 0644 "$tmp_file"',
    `mv -f "$tmp_file" '${TTM_MODPROBE_PATH}'`,
    `if [ -w '${TTM_SYSFS_PATH}' ]; then printf '%s\\n' '${pagesLimit}' > '${TTM_SYSFS_PATH}' 2>/dev/null || true; fi`,
  ];

  const script = commands.join('\n');

  return {
    totalRamBytes: ramBytes,
    pagesLimit,
    ttmCapBytes,
    ttmCapGiB,
    modprobePath: TTM_MODPROBE_PATH,
    sysfsPath: TTM_SYSFS_PATH,
    modprobeContent,
    commands,
    script,
  };
}

/**
 * Invoke graphical polkit elevation (pkexec) with shell: false to apply the TTM 85% fix.
 * Gracefully handles user cancel (exit code 126 or 127) and dryRun mode.
 */
export async function runGuiFixTtm({
  totalRamBytes,
  dryRun = false,
  execFileImpl = execFile,
} = {}) {
  const plan = buildTtmFixScript({ totalRamBytes });

  if (dryRun) {
    return {
      ok: true,
      applied: false,
      pagesLimit: plan.pagesLimit,
      ttmCapGiB: plan.ttmCapGiB,
      rebootRecommended: true,
      messageJa: `ドライラン: TTM上限を ${plan.ttmCapGiB} GiB (pages_limit=${plan.pagesLimit}) に設定するコマンドを生成しました。`,
      dryRun: true,
      script: plan.script,
      modprobePath: plan.modprobePath,
      sysfsPath: plan.sysfsPath,
    };
  }

  const { error, stderr } = await invokeExecFile(
    execFileImpl,
    'pkexec',
    ['/bin/sh', '-c', plan.script],
    {
      shell: false,
      timeout: 120_000,
      windowsHide: true,
    },
  );

  if (!error) {
    return {
      ok: true,
      applied: true,
      pagesLimit: plan.pagesLimit,
      ttmCapGiB: plan.ttmCapGiB,
      rebootRecommended: true,
      messageJa: `TTM上限を ${plan.ttmCapGiB} GiB (pages_limit=${plan.pagesLimit}) に設定しました。反映を確実にするため再起動を推奨します。`,
      dryRun: false,
    };
  }

  if (error.code === 126 || error.code === 127) {
    return {
      ok: false,
      applied: false,
      canceled: true,
      pagesLimit: plan.pagesLimit,
      ttmCapGiB: plan.ttmCapGiB,
      rebootRecommended: false,
      messageJa: 'キャンセルされました。システム設定は変更されていません。',
      dryRun: false,
    };
  }

  if (error.code === 'ENOENT') {
    return {
      ok: false,
      applied: false,
      canceled: false,
      pagesLimit: plan.pagesLimit,
      ttmCapGiB: plan.ttmCapGiB,
      rebootRecommended: false,
      messageJa: 'pkexec が見つからないため、GUI管理者認証を実行できませんでした。policykit-1 を確認してください。',
      dryRun: false,
    };
  }

  const detail = (stderr || error.message || '').trim();
  return {
    ok: false,
    applied: false,
    canceled: false,
    pagesLimit: plan.pagesLimit,
    ttmCapGiB: plan.ttmCapGiB,
    rebootRecommended: false,
    messageJa: detail
      ? `TTM設定の適用に失敗しました: ${detail}`
      : 'TTM設定の適用に失敗しました。',
    dryRun: false,
  };
}

function normalizePickerFilters(filters) {
  if (!Array.isArray(filters)) return [];
  return filters
    .map((f) => (typeof f === 'string' ? f.trim() : ''))
    .filter(Boolean);
}

function buildZenityArgs({ mode, title, initialDir, filters }) {
  const args = ['--file-selection'];
  if (mode === 'folder') {
    args.push('--directory');
  }
  if (typeof title === 'string' && title.trim()) {
    args.push('--title', title.trim());
  }
  if (typeof initialDir === 'string' && initialDir.trim()) {
    const trimmed = initialDir.trim();
    const withSlash = mode === 'folder' && !trimmed.endsWith('/') ? `${trimmed}/` : trimmed;
    args.push('--filename', withSlash);
  }
  if (mode === 'file') {
    for (const filter of normalizePickerFilters(filters)) {
      args.push('--file-filter', filter);
    }
  }
  return args;
}

function buildKdialogFilterArg(filters) {
  const list = normalizePickerFilters(filters);
  if (list.length === 0) return null;
  // Convert zenity-style "Label | *.a *.b" or "*.a" to kdialog filter string.
  const parts = list.map((entry) => {
    const pipeIdx = entry.indexOf('|');
    if (pipeIdx === -1) return entry;
    const label = entry.slice(0, pipeIdx).trim();
    const globs = entry.slice(pipeIdx + 1).trim();
    return label ? `${label} (${globs})` : globs;
  });
  return parts.join('\n');
}

function buildKdialogArgs({ mode, title, initialDir, filters }) {
  const startDir = typeof initialDir === 'string' && initialDir.trim() ? initialDir.trim() : os.homedir();
  const args = [];
  if (typeof title === 'string' && title.trim()) {
    args.push('--title', title.trim());
  }
  if (mode === 'folder') {
    args.push('--getexistingdirectory', startDir);
  } else {
    args.push('--getopenfilename', startDir);
    const kFilter = buildKdialogFilterArg(filters);
    if (kFilter) args.push(kFilter);
  }
  return args;
}

/**
 * Open a native Linux folder or file picker via zenity, falling back to kdialog.
 * Never uses shell interpolation (shell: false).
 */
export async function runNativePicker({
  mode = 'folder',
  title = '',
  initialDir = '',
  filters = [],
  execFileImpl = execFile,
} = {}) {
  if (mode !== 'folder' && mode !== 'file') {
    return {
      ok: false,
      canceled: false,
      path: null,
      messageJa: `不正なピッカーモードです: ${String(mode)}`,
    };
  }

  const zenityArgs = buildZenityArgs({ mode, title, initialDir, filters });
  const zenityResult = await invokeExecFile(execFileImpl, 'zenity', zenityArgs, {
    shell: false,
    timeout: 300_000,
    windowsHide: true,
  });

  if (!zenityResult.error) {
    const selected = zenityResult.stdout.trim();
    if (!selected) {
      return {
        ok: true,
        canceled: true,
        path: null,
        messageJa: 'キャンセルされました。',
      };
    }
    return {
      ok: true,
      canceled: false,
      path: selected,
      messageJa: `${mode === 'folder' ? 'フォルダ' : 'ファイル'}を選択しました。`,
    };
  }

  if (zenityResult.error.code === 1 || zenityResult.error.code === 5) {
    return {
      ok: true,
      canceled: true,
      path: null,
      messageJa: 'キャンセルされました。',
    };
  }

  if (zenityResult.error.code !== 'ENOENT') {
    const detail = (zenityResult.stderr || zenityResult.error.message || '').trim();
    return {
      ok: false,
      canceled: false,
      path: null,
      messageJa: detail
        ? `選択ダイアログの表示に失敗しました: ${detail}`
        : '選択ダイアログの表示に失敗しました。',
    };
  }

  // Fallback to kdialog when zenity is not installed.
  const kdialogArgs = buildKdialogArgs({ mode, title, initialDir, filters });
  const kdialogResult = await invokeExecFile(execFileImpl, 'kdialog', kdialogArgs, {
    shell: false,
    timeout: 300_000,
    windowsHide: true,
  });

  if (!kdialogResult.error) {
    const selected = kdialogResult.stdout.trim();
    if (!selected) {
      return {
        ok: true,
        canceled: true,
        path: null,
        messageJa: 'キャンセルされました。',
      };
    }
    return {
      ok: true,
      canceled: false,
      path: selected,
      messageJa: `${mode === 'folder' ? 'フォルダ' : 'ファイル'}を選択しました。`,
    };
  }

  if (kdialogResult.error.code === 1) {
    return {
      ok: true,
      canceled: true,
      path: null,
      messageJa: 'キャンセルされました。',
    };
  }

  if (kdialogResult.error.code === 'ENOENT') {
    return {
      ok: false,
      canceled: false,
      path: null,
      messageJa: 'zenity または kdialog が見つかりません。いずれかをインストールしてください。',
    };
  }

  const detail = (kdialogResult.stderr || kdialogResult.error.message || '').trim();
  return {
    ok: false,
    canceled: false,
    path: null,
    messageJa: detail
      ? `選択ダイアログの表示に失敗しました: ${detail}`
      : '選択ダイアログの表示に失敗しました。',
  };
}

function resolveAutostartDesktopPath({homeDir,desktopPath,env=process.env}={}) {
  if(typeof desktopPath==='string'&&path.isAbsolute(desktopPath))return desktopPath;
  const explicit=env?.STRATA_RX7800XT_AUTOSTART_DIR;
  if(typeof explicit==='string'&&path.isAbsolute(explicit))return path.join(explicit,AUTOSTART_DESKTOP_FILENAME);
  const xdg=env?.XDG_CONFIG_HOME;
  if(typeof xdg==='string'&&path.isAbsolute(xdg))return path.join(xdg,'autostart',AUTOSTART_DESKTOP_FILENAME);
  const baseHome = typeof homeDir === 'string' && homeDir.trim() ? homeDir.trim() : env?.HOME||os.homedir();
  return path.join(baseHome, '.config', 'autostart', AUTOSTART_DESKTOP_FILENAME);
}

export function buildAutostartDesktopEntry({ workspaceRoot = process.cwd() } = {}) {
  const scriptPath = path.resolve(workspaceRoot, LAUNCH_SCRIPT_RELATIVE_PATH);
  const execLine = `Exec=env STRATA_KV_FP8=0 ${escapeDesktopExecArg(scriptPath)}`;
  return [
    '[Desktop Entry]',
    'Type=Application',
    'Version=1.0',
    'Name=Strata RX 7800 XT',
    'Comment=Strata RX 7800 XT Local AI Desktop App (ROCm 10.2)',
    execLine,
    'Terminal=false',
    'Categories=Utility;Development;',
    'X-GNOME-Autostart-enabled=true',
    '',
  ].join('\n');
}

/**
 * Read ~/.config/autostart/strata-rx7800xt.desktop status.
 */
export function getAutostartStatus({ homeDir, desktopPath:configuredPath, env=homeDir?{}:process.env,fsApi = fs } = {}) {
  const desktopPath = resolveAutostartDesktopPath({homeDir,desktopPath:configuredPath,env});
  try {
    const content = fsApi.readFileSync(desktopPath, 'utf8');
    const text = typeof content === 'string' ? content : String(content);
    const lines=text.split(/\r?\n/);
    const start=lines.indexOf('[Desktop Entry]');
    let end=start+1;
    while(end<lines.length&&!lines[end].startsWith('['))end++;
    const section=start<0?'':lines.slice(start+1,end).join('\n');
    const execMatch = section.match(/^Exec=(.*)$/m);
    const hiddenMatch = section.match(/^Hidden=(true|false)$/im);
    const enabledMatch = section.match(/^X-GNOME-Autostart-enabled=(true|false)$/im);
    const isHidden = hiddenMatch ? hiddenMatch[1].toLowerCase() === 'true' : false;
    const isExplicitlyDisabled = enabledMatch ? enabledMatch[1].toLowerCase() === 'false' : false;
    const enabled = /^Type=Application$/m.test(section)&&Boolean(execMatch?.[1].trim())&&!isHidden&&!isExplicitlyDisabled;
    return {
      ok: true,
      enabled,
      exists: true,
      desktopPath,
      execLine: execMatch ? execMatch[1].trim() : null,
      content: text,
      messageJa: enabled ? '自動起動は有効です。' : '自動起動は無効です。',
    };
  } catch (err) {
    if (err?.code === 'ENOENT') {
      return {
        ok: true,
        enabled: false,
        exists: false,
        desktopPath,
        execLine: null,
        content: null,
        messageJa: '自動起動は無効です。',
      };
    }
    return {
      ok: false,
      enabled: false,
      exists: false,
      desktopPath,
      execLine: null,
      content: null,
      messageJa: `自動起動設定の読み取りに失敗しました: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
}

/**
 * Create/update or remove ~/.config/autostart/strata-rx7800xt.desktop.
 */
export function setAutostartEnabled({
  enabled,
  workspaceRoot = process.cwd(),
  homeDir,
  desktopPath: configuredPath,
  env=homeDir?{}:process.env,
  fsApi = fs,
} = {}) {
  if (typeof enabled !== 'boolean') {
    return {
      ok: false,
      enabled: false,
      desktopPath: resolveAutostartDesktopPath({homeDir,desktopPath:configuredPath,env}),
      changed: false,
      messageJa: 'enabled は boolean で指定してください。',
    };
  }

  const desktopPath = resolveAutostartDesktopPath({homeDir,desktopPath:configuredPath,env});
  if (enabled) {
    const dir = path.dirname(desktopPath);
    try {
      const content = buildAutostartDesktopEntry({ workspaceRoot });
      try {
        if(!fsApi.lstatSync(desktopPath).isSymbolicLink()&&fsApi.readFileSync(desktopPath,'utf8')===content)
          return {ok:true,enabled:true,desktopPath,changed:false,content,messageJa:'ログイン時の自動起動はすでに有効です。'};
      } catch(err){if(err?.code!=='ENOENT')throw err;}
      fsApi.mkdirSync(dir, { recursive: true });
      const temp=path.join(dir,'.'+path.basename(desktopPath)+'.'+process.pid+'.'+Math.random().toString(36).slice(2)+'.tmp');
      try{
        fsApi.writeFileSync(temp,content,{encoding:'utf8',mode:0o600,flag:'wx'});
        fsApi.renameSync(temp,desktopPath);
      }catch(err){if(err?.code!=='EEXIST')try{fsApi.unlinkSync(temp);}catch{}throw err;}
      return {
        ok: true,
        enabled: true,
        desktopPath,
        changed: true,
        content,
        messageJa: 'ログイン時の自動起動を有効にしました。',
      };
    } catch (err) {
      return {
        ok: false,
        enabled: false,
        desktopPath,
        changed: false,
        messageJa: `自動起動設定の保存に失敗しました: ${err instanceof Error ? err.message : String(err)}`,
      };
    }
  }

  try {
    let existed = true;
    try {
      fsApi.unlinkSync(desktopPath);
    } catch (err) {
      if (err?.code === 'ENOENT') {
        existed = false;
      } else {
        throw err;
      }
    }
    return {
      ok: true,
      enabled: false,
      desktopPath,
      changed: existed,
      content: null,
      messageJa: 'ログイン時の自動起動を無効にしました。',
    };
  } catch (err) {
    return {
      ok: false,
      enabled: true,
      desktopPath,
      changed: false,
      messageJa: `自動起動設定の削除に失敗しました: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
}

/**
 * Validate that targetPath exists and is a directory, then open it via xdg-open (detached, shell: false).
 */
export function openFolderInFileManager({
  targetPath,
  spawnImpl = spawn,
  fsApi = fs,
} = {}) {
  if (typeof targetPath !== 'string' || !targetPath.trim()) {
    return {
      ok: false,
      path: null,
      error: 'invalid_path',
      messageJa: '開くフォルダのパスが指定されていません。',
    };
  }

  const resolvedPath = path.resolve(targetPath.trim());
  let stat;
  try {
    stat = fsApi.statSync(resolvedPath);
  } catch (err) {
    return {
      ok: false,
      path: resolvedPath,
      error: err?.code === 'ENOENT' ? 'not_found' : 'stat_failed',
      messageJa: err?.code === 'ENOENT'
        ? `指定されたフォルダが見つかりません: ${resolvedPath}`
        : `フォルダを確認できませんでした: ${err instanceof Error ? err.message : String(err)}`,
    };
  }

  if (!stat || typeof stat.isDirectory !== 'function' || !stat.isDirectory()) {
    return {
      ok: false,
      path: resolvedPath,
      error: 'not_a_directory',
      messageJa: `指定されたパスはフォルダではありません: ${resolvedPath}`,
    };
  }

  try {
    const child = spawnImpl('xdg-open', [resolvedPath], {
      detached: true,
      stdio: 'ignore',
      shell: false,
    });
    child?.on?.('error', () => { /* ignore missing xdg-open so host never crashes */ });
    if (child && typeof child.unref === 'function') {
      child.unref();
    }
    return {
      ok: true,
      path: resolvedPath,
      messageJa: 'ファイルマネージャでフォルダを開きました。',
    };
  } catch (err) {
    return {
      ok: false,
      path: resolvedPath,
      error: 'spawn_failed',
      messageJa: `ファイルマネージャの起動に失敗しました: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
}
