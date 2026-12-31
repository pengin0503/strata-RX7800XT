import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import './styles/kit/tokens.css';
import './styles/kit/components.css';
import './styles/app.css';
import { installHostToken } from './lib/host-token';
import { App } from './app/App';
import { installDropGuard } from './components/DropZone';
import { startRecovery } from './lib/recovery';
import { translationsReady } from './lib/i18n';
import { prepareUiResume } from './lib/ui-resume';

const el = document.getElementById('root');
if (!el) throw new Error('#root missing');

installHostToken();   // #7130: before any request, the page's changes carry the host's launch secret
installDropGuard();
startRecovery();

const syncWindowVisibility = () => {
  document.documentElement.toggleAttribute('data-window-hidden', document.visibilityState === 'hidden');
};
syncWindowVisibility();
document.addEventListener('visibilitychange', syncWindowVisibility);

// Upstream v0.2.45 Web UI R4: read the host's SQLite draft journal before the
// router/composer mount, then let hydrateInitialUiResume restore unsent input.
const monitorOnly = new URLSearchParams(window.location.search).get('monitorWindow') === '1';
void (monitorOnly ? Promise.resolve() : prepareUiResume()).finally(() => {
  void translationsReady().then(() => {
    createRoot(el).render(
      <StrictMode>
        <App />
      </StrictMode>,
    );
  });
});

import './styles/annotation-fixes.css';

// Loaded last: the shared depth, material and interaction treatment. See the
// header of the file for the order of the layers and why it sits here.
import './styles/liquid.css';
