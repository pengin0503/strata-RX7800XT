/**
 * D5: a models folder that cannot be read (EACCES/EPERM/EROFS) is shown as offline in Storage and in
 * the Models list. The host keeps both settings files and the model list as they were; nothing is
 * deleted and no automatic takeover runs. Reconnecting or fixing permissions clears the notice.
 */
export interface OfflineFolderLike {
  dataFolderOffline?: boolean;
}

export const OFFLINE_FOLDER_MESSAGE = 'Your models folder is offline.';
export const OFFLINE_FOLDER_NEXT = 'Strata cannot read that folder right now. Your settings and models are left untouched. Check the drive or its permissions, then try again.';

export function dataFolderOfflineNotice(native: OfflineFolderLike | null | undefined): { message: string; next: string } | null {
  return native?.dataFolderOffline === true ? { message: OFFLINE_FOLDER_MESSAGE, next: OFFLINE_FOLDER_NEXT } : null;
}
