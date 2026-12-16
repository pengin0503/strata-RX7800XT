// serve/web/chatstore.js - the saved chats, kept in this browser (IndexedDB, database "strata", store "chats", one record per
// chat). Ported from PR #1787 by Scotty-Hudson. A chat can be several megabytes and localStorage holds about 5 MB for the whole
// page, so the chats live here and only small keys (which chat is open, the settings) stay in localStorage. Nothing goes to the
// server: the server has no endpoint for chats and never sees a title.
//
// Where the browser will not keep it (a private window, a blocked or full store) the list lives in memory for the visit, and
// onProblem(kind) tells the page once: "memory" (no store), "quota" (full), "failed" (a write the browser refused).
"use strict";
(function (root) {
  function createChatStore({indexedDB: idb, onProblem = () => {}} = {}) {
    let db = null, opening = null, told = false;
    const problem = (kind) => { if (!told) { told = true; onProblem(kind); } };
    function disconnect(connection) {
      if (connection !== db) return;
      db = null;
      connection.close?.();
      problem("memory");
    }
    function open() {
      return new Promise((resolve) => {
        let r, blocked = false;
        // Some browsers throw on reading the indexedDB property, before open().
        try { r = (idb === undefined ? root.indexedDB : idb).open("strata", 1); }
        catch (_) { resolve(null); return; }
        r.onupgradeneeded = () => {
          const d = r.result;
          if (!d.objectStoreNames.contains("chats")) d.createObjectStore("chats", {keyPath: "id"});
        };
        r.onsuccess = () => {
          const connection = r.result;
          // A blocked open can succeed later. Release the orphan so it cannot block other tabs.
          if (blocked || !connection.objectStoreNames.contains("chats")) {
            connection.close?.();
            resolve(null);
            return;
          }
          connection.onversionchange = connection.onclose = () => disconnect(connection);
          resolve(connection);
        };
        r.onerror = () => resolve(null);
        r.onblocked = () => { blocked = true; resolve(null); };
      });
    }
    async function start() {
      if (db) return true;
      if (!opening) opening = open().then(connection => {
        opening = null;
        db = connection;
        if (!db) problem("memory");
        return !!db;
      });
      return opening;
    }
    function all() {
      return new Promise((resolve) => {
        const connection = db;
        if (!connection) { resolve([]); return; }
        // Never mistake a failed read for an empty database and migrate into it.
        const failed = () => { disconnect(connection); resolve([]); };
        try {
          const req = connection.transaction("chats", "readonly").objectStore("chats").getAll();
          req.onsuccess = () => resolve(req.result || []);
          req.onerror = req.transaction.onabort = failed;
        } catch (_) { failed(); }
      });
    }
    function write(method, value) {
      if (!db) return;
      const warn = error => problem(error?.name === "QuotaExceededError" ? "quota" : "failed");
      try {
        const t = db.transaction("chats", "readwrite");
        // The request error bubbles before transaction.error is populated.
        t.onerror = t.onabort = event => warn(event?.target?.error || t.error);
        t.objectStore("chats")[method](value);
      } catch (error) { warn(error); }
    }
    function put(chat) { write("put", chat); }
    function remove(id) { write("delete", id); }
    return {start, all, put, remove, get usable() { return !!db; }};
  }
  const api = {createChatStore};
  root.StrataChatStore = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
