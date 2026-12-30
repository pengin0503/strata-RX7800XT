export const lastModelKey = 'strata.local.lastModel.v1';
export const launchKey = (path: string, engine: string) => 'strata.local.launch.v1:' + engine + ':' + path;
export const standaloneLaunchKey = 'strata.local.launch.v1:standalone';

export const contextSizes = [262144, 131072, 65536, 32768, 8192, 4096];
export const swiftContextSizes = [32768, 65536, 131072];
export const defaultSwiftCtx = 32768;
export type Gpu2Mode = 'auto' | 'cuda' | 'off';

// Only restore controls, never executable paths or arbitrary engine arguments.
export function launchSettings(raw: string | null) {
  let value: Record<string, unknown> = {};
  try {
    const parsed = raw && JSON.parse(raw);
    if (parsed && typeof parsed === 'object') value = parsed;
  } catch { /* Ignore incomplete browser storage. */ }
  const context = (n: unknown) => typeof n === 'number' && contextSizes.includes(n) ? n : undefined;
  const swiftContext = (n: unknown) => typeof n === 'number' && swiftContextSizes.includes(n) ? n : defaultSwiftCtx;
  const gpu2: Gpu2Mode = value.gpu2 === 'cuda' || value.gpu2 === 'off' ? value.gpu2 : 'auto';
  return {
    gpu2,
    contexts: { single: context(value.single), dual: context(value.dual) },
    swiftCtx: swiftContext(value.swiftCtx),
    dflash2: value.dflash2 !== false,
    draft: typeof value.draft === 'string' ? value.draft : '',
    reasoningGuard: value.reasoningGuard !== false,
    compressedKv: value.compressedKv === true,
    preset: value.preset === 'code' || value.preset === 'off' ? value.preset : 'ja',
    llamaCtx: typeof value.llamaCtx === 'string' && /^[1-9]\d{0,6}$/.test(value.llamaCtx) ? value.llamaCtx : '4096',
    modelPath: typeof value.modelPath === 'string' && value.modelPath.length > 0 && value.modelPath.length <= 4096 && !/[\0\r\n]/.test(value.modelPath) ? value.modelPath : '',
  };
}

export function matchesLocalModel(name: string, quant: string, arch: string | undefined, query: string) {
  const simplify = (s: string) => s.toLowerCase().replace(/[_.\s-]+/g, '');
  const text = simplify([name, quant, arch].join(' '));
  return query.trim().split(/\s+/).every(term => text.includes(simplify(term)));
}

export const operationLabels = {
  checking: '起動条件を確認中',
  releasing: '前のモデルを停止してメモリを解放中',
  loading: 'モデルを読み込み中',
  cancelling: '読み込みをキャンセル中',
  stopping: 'モデルを停止中',
};

export interface LocalOperation {
  id: string;
  modelPath: string;
  backend?: string;
  phase: keyof typeof operationLabels;
  startedAt: number;
}

export function launchFailureMessage(detail: string, engine?: string) {
  if (/Chat registration failed/i.test(detail))
    return 'モデルは起動しましたが、チャットに登録できませんでした。接続設定を確認してください。';
  if (/llama-server missing/i.test(detail))
    return 'llama-server が見つかりません。STRATA_LLAMA_SERVER_BIN のパスを確認してください。';
  if (/KFD kernels missing|Glimmer KFD が見つかりません|strata-glimmer binary not found/i.test(detail))
    return 'Glimmer の実行ファイルまたはカーネルがありません。ビルドと配置を確認してください。';
  if (/DFlash-2 model missing/i.test(detail))
    return 'ドラフトモデルがありません。別のドラフトモデルを選ぶか、DFlash-2 をオフにしてください。';
  if (/LoRA adapters are unavailable on KFD/i.test(detail))
    return 'この KFD エンジンでは LoRA を使えません。LoRA を外すか、別のエンジンを選んでください。';
  if (/KV 圧縮には Glimmer KFD と 256K 以下のコンテキストが必要/i.test(detail))
    return 'KV 圧縮を使うには Glimmer KFD と 256K 以下のコンテキストが必要です。コンテキスト長を短くするか、KV 圧縮をオフにしてください。';
  if (/STRATA_KFD_CHAT_CACHE_MIB must be an integer/i.test(detail))
    return '会話キャッシュの設定値が正しくありません。環境変数 STRATA_KFD_CHAT_CACHE_MIB を 0〜1024 の整数にしてください。';
  if (/Swift の起動に必要|pack が一致しません/.test(detail))
    return 'Swift のファイル構成が一致しません。詳細にあるファイルとモデルの組み合わせを確認してください。';
  if (/EACCES|permission denied/i.test(detail))
    return 'ファイルにアクセスできません。モデルと推論エンジンのアクセス権を確認してください。';
  if (/out of memory|VRAM alloc failed|exceeds .*VRAM cap|insufficient (?:vram|memory)|(?:vram|memory).*(?:不足|exceeded)|failed to allocate|hipErrorOutOfMemory|exited(?: early)? \((?:137|SIGKILL)\)/i.test(detail))
    return 'メモリが不足しています。' + (engine === 'swift'
      ? 'GPU を使う他のアプリを閉じるか、DFlash-2 をオフにしてください。'
      : 'コンテキスト長を短くするか、より小さいモデルを選んでください。');
  if (/モデルの状態が変わりました|モデルが切り替わりました|この読み込みはすでに終了しています|Local model startup was superseded/i.test(detail))
    return '読み込みの途中で状態が変わりました。現在の状態を確認して、もう一度お試しください。';
  if (/timed out|timeout/i.test(detail))
    return '起動がタイムアウトしました。GPU の空き容量と他のモデルの稼働状況を確認してください。';
  if (/EADDRINUSE|address already in use/i.test(detail))
    return '起動用ポートが使用中です。同じポートを使うアプリを停止してください。';
  if (/ENOENT|no such file|model not found|Expected a GGUF|Split GGUF|shards? (?:is missing|do not form|declare|in the same folder)|missing (?:tensors|or mismatched shard)/i.test(detail))
    return 'モデルファイルを確認できません。分割ファイルを含めて保存場所を確認し、選び直してください。';
  return 'モデルを読み込めませんでした。詳細を開き、ファイルと起動設定を確認してください。';
}
