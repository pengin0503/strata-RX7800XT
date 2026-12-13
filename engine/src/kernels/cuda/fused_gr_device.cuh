// Included in fused_gr.cu's anonymous namespace after the runtime headers.
// One host read slice does not switch devices. Share its successful HIP
// query across variant, norm and tile selection, never across slices.
struct GrReadDevice {
    int ordinal = -1;

    static GrReadDevice query(int& dev) {
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) return {dev};
        return {};
    }

    bool get(int& dev) const {
        if (ordinal < 0) return cudaGetDevice(&dev) == cudaSuccess;
        dev = ordinal;
        return true;
    }
};
