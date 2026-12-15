// The cell->pool mapping shared by stock chunks and the MTP tiled pass.
// Included inside a device function, with one slot per live selected ID.
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = __ldg(ids + c0 + t);
            if (cell >= 0) {
                const bool ps4 = (page_size == 4);
                const int blk = ps4 ? (cell >> 2) : (cell / page_size);
                const int off = ps4 ? (cell & 3)  : (cell % page_size);
                const long long page = (long long) __ldg(p.page_table + blk);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + off;
            }
        }
        srow[t] = r;
    }
