import { tr } from '../lib/i18n';
import { Select, Slider, type IconName } from './ui';
import { CHAT_BUDGET_STEPS, CHAT_EFFORT_CHOICES, formatThinkingBudget, setChatDefaults, useStore } from '../lib/store';

/** The composer's own names, so a default and the chat's own menu never show two words for one thing. */
const MODES: { value: string; label: string; icon: IconName }[] = [
  { value: 'chat', label: 'Chat only', icon: 'chat' },
  { value: 'manual', label: 'Ask first', icon: 'shield' },
  { value: 'plan', label: 'Read only', icon: 'search' },
  { value: 'bypass', label: 'Auto', icon: 'bolt' },
];
const MODE_ICON: Record<string, IconName> = Object.fromEntries(MODES.map(m => [m.value, m.icon]));

/** What every new conversation starts with (Settings → General). Each chat can still be changed inside itself. */
export function ChatDefaultsSetting() {
  const defaults = useStore(s => s.chatDefaults);
  return <div className="chat-defaults-grid">
    <div className="chat-defaults-row"><span className="xs muted">{tr("What a new chat may do")}</span><Select ariaLabel={tr("What a new chat may do")} value={defaults.mode} optionIcon={v => MODE_ICON[v] ?? 'chat'} options={MODES.map(m => ({ value: m.value, label: tr(m.label) }))} onChange={mode => setChatDefaults({ mode: mode as typeof defaults.mode })} /></div>
    <div className="chat-defaults-row"><span className="xs muted">{tr("How deeply a new chat thinks")}</span><Slider value={Math.max(0, CHAT_EFFORT_CHOICES.indexOf(defaults.thinking))} steps={CHAT_EFFORT_CHOICES.map((_, index) => index)} formatValue={index => CHAT_EFFORT_CHOICES[index] ?? defaults.thinking} ariaLabel="How deeply a new chat thinks" onChange={index => { const thinking = CHAT_EFFORT_CHOICES[index]; if (thinking) setChatDefaults({ thinking }); }} /></div>
    <div className="chat-defaults-row"><span className="xs muted">{tr("How long a new chat's answer may be")}</span><Slider value={defaults.thinkingBudget} steps={CHAT_BUDGET_STEPS} formatValue={formatThinkingBudget} ariaLabel="How long a new chat's answer may be" disabled={defaults.thinking === 'Off'} onChange={thinkingBudget => setChatDefaults({ thinkingBudget })} /></div>
  </div>;
}
