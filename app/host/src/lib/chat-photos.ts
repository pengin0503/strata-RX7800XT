import { useSyncExternalStore } from 'react';
export interface ChatPhoto { id: string; name: string }
const queues = new Map<string, ChatPhoto[]>(), listeners = new Set<() => void>(), empty: ChatPhoto[] = [];
const key = (id?: string | null) => id ?? 'new';
const notify = () => { listeners.forEach(fn => fn()); };
const nextPhotoId = () => (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function' ? crypto.randomUUID() : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`);

function database() {
    if(typeof indexedDB==='undefined')return Promise.reject(new Error('Could not store this picture. Check browser storage.'));
    return new Promise<IDBDatabase>((resolve, reject) => {
        let request: IDBOpenDBRequest;
        try { request = indexedDB.open('strata-photos', 1); } catch { reject(new Error('Could not store this picture. Check browser storage.')); return; }
        request.onupgradeneeded = () => { if (!request.result.objectStoreNames.contains('photos')) request.result.createObjectStore('photos'); };
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(new Error('Could not store this picture. Check browser storage.'));
        request.onblocked=() => reject(new Error('Could not store this picture. Check browser storage.'));
    });
}

export function useChatPhotos(id?: string | null) {
    return useSyncExternalStore(fn => { listeners.add(fn); return () => listeners.delete(fn); }, () => queues.get(key(id)) ?? empty);
}

/** A big picture (a screenshot of a large screen) is made smaller so it can be sent: at most 2048 pixels on the long side, as a JPEG, under 2 MB. */
export async function shrinkPicture(file: File, limit = 2 * 1024 * 1024): Promise<File> {
    if (!Number.isFinite(limit) || limit <= 0) throw new Error('Choose a picture smaller than 2 MB.');
    if (file.size <= limit) return file;
    if (typeof createImageBitmap !== 'function' || typeof document === 'undefined') throw new Error('Choose a picture smaller than 2 MB.');
    const bitmap = await createImageBitmap(file);
    try {
        const maxDim = Math.max(bitmap.width, bitmap.height);
        if (!Number.isFinite(maxDim) || maxDim <= 0) throw new Error('Choose a picture smaller than 2 MB.');
        let side = Math.min(1, 2048 / maxDim);
        for (let round = 0; round < 5; round++) {
            const canvas = document.createElement('canvas');
            let blob: Blob | null = null;
            try {
                canvas.width = Math.max(1, Math.round(bitmap.width * side));
                canvas.height = Math.max(1, Math.round(bitmap.height * side));
                const context = canvas.getContext('2d');
                if (!context) break;
                context.fillStyle = '#fff';
                context.fillRect(0, 0, canvas.width, canvas.height);
                context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
                blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/jpeg', round < 2 ? 0.9 : 0.75));
            } finally { canvas.width=0;canvas.height=0; }
            if (blob && blob.size <= limit) return new File([blob], file.name.replace(/[.][a-z0-9]+$/i, '') + '.jpg', { type: 'image/jpeg' });
            side *= 0.75;
        }
        throw new Error('Choose a picture smaller than 2 MB.');
    } finally{bitmap.close?.();}
}

export async function attachChatPhoto(file: File, id?: string | null) {
    if (!['image/png', 'image/jpeg', 'image/webp'].includes(file.type)) throw new Error('Attach a PNG, JPEG or WebP picture. Other images can be opened in preview.');
    file = await shrinkPicture(file);
    const k = key(id);
    if ((queues.get(k) ?? empty).length >= 3) throw new Error('Attach up to three pictures per message.');
    const photo = { id: nextPhotoId(), name: file.name };
    const db = await database();
    try {
        await new Promise<void>((resolve, reject) => {
            const tx = db.transaction('photos', 'readwrite');
            tx.objectStore('photos').put(file, photo.id);
            tx.oncomplete = () => resolve();
            tx.onerror = () => reject(new Error('This picture could not be saved.'));
            tx.onabort=() => reject(new Error('This picture could not be saved.'));
        });
    } finally{db.close();}
    const latest = queues.get(k) ?? empty;
    if (latest.length >= 3) {
        void deleteStoredChatPhotos([photo.id]);
        throw new Error('Attach up to three pictures per message.');
    }
    queues.set(k, [...latest, photo]);
    notify();
    return photo;
}

export async function deleteStoredChatPhotos(ids: Iterable<string>): Promise<void> {
    if (typeof indexedDB === 'undefined') return;
    const list = [...ids].filter(Boolean);
    if (!list.length) return;
    try {
        const db = await database();
        try {
            await new Promise<void>(resolve => {
                const tx = db.transaction('photos', 'readwrite');
                const store = tx.objectStore('photos');
                for (const photoId of list) store.delete(photoId);
                tx.oncomplete = () => resolve();
                tx.onerror = () => resolve();
                tx.onabort=() => resolve();
            });
        } finally{db.close();}
    } catch { /* best effort cleanup */ }
}

export function removeChatPhoto(photo: string, id?: string | null) {
    const k = key(id);
    const prev = queues.get(k);
    if (!prev?.length) { void deleteStoredChatPhotos([photo]); return; }
    const next = prev.filter(i => i.id !== photo);
    if (next.length) queues.set(k, next); else queues.delete(k);
    notify();
    void deleteStoredChatPhotos([photo]);
}

export function dropChatPhotoQueue(id: string) {
    const dropped = queues.get(key(id)) ?? empty;
    if (dropped.length) { queues.delete(key(id)); notify(); void deleteStoredChatPhotos(dropped.map(p => p.id)); }
}

export function pendingChatPhotos(id?: string | null) { return queues.get(key(id)) ?? empty; }

export function takeChatPhotos(id?: string | null) {
    const k = key(id);
    const value = queues.get(k) ?? [];
    if (queues.delete(k) && value.length) notify();
    return value;
}

/** The stored picture itself, for uploading it to the host. */
export async function photoBlob(photo: ChatPhoto): Promise<Blob> {
    const db = await database();
    let file: Blob | undefined;
    try {
        file = await new Promise<Blob | undefined>((resolve, reject) => {
            const tx = db.transaction('photos', 'readonly');
            const request = tx.objectStore('photos').get(photo.id);
            request.onsuccess = () => resolve(request.result);
            request.onerror = () => reject(new Error('Could not read the attached picture.'));
            tx.onabort=() => reject(new Error('Could not read the attached picture.'));
        });
    } finally{db.close();}
    if (!file) throw new Error(`${photo.name} is no longer in browser storage. Attach it again.`);
    return file;
}

/** Upload the pictures of a message to the chat (POST /api/chat/upload); the host answers an id for each, which the send names as imageIds. */
export async function uploadChatPhotos(photos: ChatPhoto[], sessionId: string): Promise<string[]> {
    const ids: string[] = [];
    for (const photo of photos) {
        const blob = await photoBlob(photo);
        const res = await fetch(`${(globalThis as { __STRATA_HOST__?: string }).__STRATA_HOST__ ?? ''}/api/chat/upload?sessionId=${encodeURIComponent(sessionId)}&name=${encodeURIComponent(photo.name)}`, { method: 'POST', headers: { 'content-type': blob.type || 'application/octet-stream' }, body: blob });
        const data = await res.json().catch(() => ({})) as { files?: { id: string | null; kind: string }[]; error?: string };
        if (!res.ok) throw new Error(data.error || 'The picture could not be sent. Try another one.');
        const id = data.files?.find(f => f.kind === 'image' && f.id)?.id;
        if (!id) throw new Error('The picture could not be read. Use a PNG, JPEG or WebP picture.');
        ids.push(id);
    }
    return ids;
}

export async function photoData(photo: ChatPhoto) {
    const db = await database();
    let file: Blob | undefined;
    try {
        file = await new Promise<Blob | undefined>((resolve, reject) => {
            const tx = db.transaction('photos', 'readonly');
            const request = tx.objectStore('photos').get(photo.id);
            request.onsuccess = () => resolve(request.result);
            request.onerror = () => reject(new Error('Could not read this picture.'));
            tx.onabort=() => reject(new Error('Could not read this picture.'));
        });
    } finally{db.close();}
    if (!file) throw new Error(`${photo.name} is no longer in browser storage. Attach it again.`);
    return new Promise<{ name: string; url: string }>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve({ name: photo.name, url: String(reader.result) });
        reader.onerror = () => reject(new Error('Could not read this picture.'));
        reader.onabort = () => reject(new Error('Could not read this picture.'));
        reader.readAsDataURL(file);
    });
}

/** Keep at most three pictures in the inference context, including this turn. Originals remain in IndexedDB. */
export function photoHistorySlots(messages: { photos?: ChatPhoto[] }[], currentCount: number) {
    const count = Number.isFinite(currentCount) ? Math.max(0, currentCount) : 0;
    let room = Math.max(0, 3 - count);
    const slots = new Set<string>();
    for (let m = messages.length - 1; m >= 0 && room; m--) for (let p = (messages[m].photos?.length ?? 0) - 1; p >= 0 && room; p--) { slots.add(`${m}:${p}`); room--; }
    return slots;
}
