// Plain-language recovery messages for every local model launcher failure the GUI can surface.
import test from 'node:test';
import assert from 'node:assert/strict';
import { launchFailureMessage, launchSettings, operationLabels, lastModelKey, launchKey } from '../src/lib/local-launch.ts';

test('KFD-specific failures get actionable plain words instead of the generic fallback', () => {
  const generic = launchFailureMessage('some unknown detail');
  const cases = [
    ['LoRA adapters are unavailable on KFD.', /LoRA/],
    ['KV 圧縮には Glimmer KFD と 256K 以下のコンテキストが必要です。', /コンテキスト/],
    ['STRATA_KFD_CHAT_CACHE_MIB must be an integer in [0, 1024]', /STRATA_KFD_CHAT_CACHE_MIB/],
    ['strata-glimmer-kfd exited (137)', /メモリが不足/],
    ['strata-glimmer-kfd exited (SIGKILL)', /メモリが不足/],
    ['モデルの状態が変わりました。読み込み状態を確認してください。', /状態が変わりました/],
    ['モデルが切り替わりました。', /状態が変わりました/],
    ['この読み込みはすでに終了しています。', /状態が変わりました/],
  ];
  for (const [detail, expected] of cases) {
    const msg = launchFailureMessage(detail);
    assert.match(msg, expected, detail);
    assert.notEqual(msg, generic, `plain message must not collapse to generic fallback: ${detail}`);
  }
});

test('existing launcher mappings keep their plain next step and raw detail stays for Details', () => {
  assert.match(launchFailureMessage('Chat registration failed: 409'), /チャットに登録できませんでした/);
  assert.match(launchFailureMessage('KFD kernels missing in /opt/kfd'), /カーネルがありません/);
  assert.match(launchFailureMessage('DFlash-2 model missing. Select a drafter'), /ドラフトモデルがありません/);
  assert.match(launchFailureMessage('hipErrorOutOfMemory', 'swift'), /DFlash-2 をオフ/);
  assert.match(launchFailureMessage('Timed out waiting for strata-glimmer'), /タイムアウト/);
  assert.match(launchFailureMessage('EADDRINUSE'), /ポートが使用中/);
  assert.match(launchFailureMessage('ENOENT: no such file'), /モデルファイルを確認できません/);
});

test('persisted launch controls validate safely and cover every operation phase shown in the GUI', () => {
  const s = launchSettings(JSON.stringify({ single: 8192, dual: 4096, gpu2: 'cuda', dflash2: false, reasoningGuard: false, compressedKv: true, preset: 'code', llamaCtx: '../evil' }));
  assert.equal(s.gpu2, 'cuda');
  assert.deepEqual(s.contexts, { single: 8192, dual: 4096 });
  assert.equal(s.dflash2, false);
  assert.equal(s.reasoningGuard, false);
  assert.equal(s.compressedKv, true);
  assert.equal(s.preset, 'code');
  assert.equal(s.llamaCtx, '4096');
  const fallback = launchSettings('{bad json');
  assert.equal(fallback.gpu2, 'auto');
  assert.equal(fallback.dflash2, true);
  assert.equal(fallback.preset, 'ja');
  for (const phase of ['checking', 'releasing', 'loading', 'cancelling', 'stopping'])
    assert.match(operationLabels[phase], /\S/);
  assert.match(lastModelKey, /^strata\./);
  assert.match(launchKey('/a/b.gguf', 'kfd'), /kfd/);
});
