/** Locate catalog weights in a Strata folder or directly inside an existing GGUF folder. */
import { closeSync, constants, fstatSync, openSync, readSync, realpathSync, statSync } from 'node:fs';
import { isAbsolute, join, relative, sep } from 'node:path';
import {ggufStatIdentity} from './gguf.mjs';

export function matchesGGUF(file, bytes, directory) {
  let fd;
  try {
    const root=realpathSync(directory), resolved=realpathSync(file);
    const inside=relative(root,resolved);
    if(inside==='..'||inside.startsWith('..'+sep)||isAbsolute(inside))return false;
    fd=openSync(resolved,constants.O_RDONLY|constants.O_NONBLOCK);
    const stat=fstatSync(fd,{bigint:true});
    if(!stat.isFile()||!Number.isSafeInteger(bytes)||bytes<4||stat.size!==BigInt(bytes))return false;
    const identity=ggufStatIdentity(stat);
    const magic=Buffer.allocUnsafe(4);
    let got=0;
    while(got<magic.length){const n=readSync(fd,magic,got,magic.length-got,got);if(!n)return false;got+=n;}
    return magic.toString()==='GGUF'&&realpathSync(file)===resolved&&
      ggufStatIdentity(fstatSync(fd,{bigint:true}))===identity&&ggufStatIdentity(statSync(resolved,{bigint:true}))===identity;
  } catch { return false; }
  finally { if (fd !== undefined) closeSync(fd); }
}

export function locateModelFile(directory, model) {
  const nested = join(directory, model.id, model.source.file);
  if (matchesGGUF(nested, model.source.bytes, directory)) return nested;
  const flat = join(directory, model.source.file);
  // The design catalog deliberately has ambiguous filenames across model families.
  if (!model.designOnly && matchesGGUF(flat, model.source.bytes, directory)) return flat;
  return null;
}
