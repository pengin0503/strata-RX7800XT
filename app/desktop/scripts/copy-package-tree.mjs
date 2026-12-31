import { cpSync, realpathSync } from 'node:fs';
import { relative, sep } from 'node:path';

// pnpm packages may be symlinks into .pnpm/.../node_modules. Exclude
// dependencies relative to the resolved package, not to its symlink.
export function copyPackageTree(from, to) {
  const root = realpathSync(from);
  cpSync(root, to, { recursive: true, dereference: true,
    filter: file => !relative(root, file).split(sep).includes('node_modules') });
}
