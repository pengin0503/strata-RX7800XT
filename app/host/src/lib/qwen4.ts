/**
 * Qwen4-35B-A3B identifiers and thinking levels used by the composer.
 * Superseded fit and backend compatibility tables were removed: no GUI flow reads them.
 */
export const QWEN4_EFFORT_MENU = ['Off', 'Low', 'High', 'X-High'];
export const QWEN4_DEFAULT_EFFORT_MENU = 'High';
export const isQwen4Model = (arch?: string | null, model?: string | null) => arch === 'qwen4exp_q4_lite' || /^qwen4-35b-a3b/i.test(String(model ?? ''));
