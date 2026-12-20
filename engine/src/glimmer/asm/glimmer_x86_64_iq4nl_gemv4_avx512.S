#if defined(__x86_64__) && !defined(_WIN32)
    .text

// ============================================================================
// Read-only lookup tables and constants
// ============================================================================
    .section .rodata
    .p2align 6
.Lkvalues_iq4nl_u8:
    // kvalues_iq4nl[0..15] + 128 (all strictly unsigned bytes in [1, 241]):
    // {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113} + 128
    .byte   1,  24,  45,  63,  79,  93, 106, 118
    .byte 129, 141, 153, 166, 181, 197, 217, 241
    .byte   1,  24,  45,  63,  79,  93, 106, 118
    .byte 129, 141, 153, 166, 181, 197, 217, 241
    .byte   1,  24,  45,  63,  79,  93, 106, 118
    .byte 129, 141, 153, 166, 181, 197, 217, 241
    .byte   1,  24,  45,  63,  79,  93, 106, 118
    .byte 129, 141, 153, 166, 181, 197, 217, 241

    .p2align 6
.Lbcast_d01_idx:
    .long 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1

    .p2align 5
.Lq4k_perm_idx:
    // Maps [s0, s2, s4, s6, s1, s3, s5, s7] -> [s0, s1, s2, s3, s4, s5, s6, s7]
    .long 0, 4, 1, 5, 2, 6, 3, 7

    .text

// ============================================================================
// extern "C" float glimmer_asm_iq4nl_q8_dot_avx512(
//     const void* w_iq4nl,   // %rdi
//     const void* x_q8_1,    // %rsi
//     size_t n_blocks);      // %rdx
//
// Exact GGML IQ4_NL (18B/32w) x Q8_1 (36B/32w) dot product using:
//   - vpshufb with unsigned-shifted LUT (kvalues_iq4nl + 128)
//   - vpdpbusd (unsigned x signed -> int32) for both u*x and 1*x
//   - Exact bias removal: sum(w*x) = sum(u*x) - (sum(x) << 7)
//   - vcvtph2ps + vfmadd231ps for FP32 accumulation
// ============================================================================
    .globl glimmer_asm_iq4nl_q8_dot_avx512
    .type glimmer_asm_iq4nl_q8_dot_avx512, @function
    .p2align 4
glimmer_asm_iq4nl_q8_dot_avx512:
    vxorps      %zmm0, %zmm0, %zmm0          // FP32 accumulator (16 lanes)
    testq       %rdx, %rdx
    jz          .Liq4_done

    vmovdqa64   .Lkvalues_iq4nl_u8(%rip), %zmm16  // 64B: 4x 16B u_iq4nl LUT
    vmovdqa64   .Lbcast_d01_idx(%rip), %zmm17     // [0*8, 1*8]
    movl        $0x0F0F0F0F, %eax
    vpbroadcastd %eax, %zmm18                     // 0x0F nibble mask
    movl        $0x01010101, %eax
    vpbroadcastd %eax, %zmm19                     // 0x01 byte mask for sum(x)

    // Process 2 blocks (64 weights) per iteration
    cmpq        $2, %rdx
    jb          .Liq4_tail

    .p2align 4
.Liq4_loop2:
    // Load 16B qs from block 0 and block 1
    vmovdqu     2(%rdi), %xmm1                    // b0.qs[0..15]
    vmovdqu     20(%rdi), %xmm2                   // b1.qs[0..15]

    // Build 64B nibbles: [b0_lo, b0_hi, b1_lo, b1_hi]
    vpsrld      $4, %xmm1, %xmm3
    vpsrld      $4, %xmm2, %xmm4
    vinserti128 $1, %xmm3, %ymm1, %ymm1           // [b0_lo, b0_hi]
    vinserti128 $1, %xmm4, %ymm2, %ymm2           // [b1_lo, b1_hi]
    vinserti64x4 $1, %ymm2, %zmm1, %zmm1          // [b0_lo, b0_hi, b1_lo, b1_hi]
    vpandd      %zmm18, %zmm1, %zmm1              // mask 0x0F

    // Lookup unsigned-shifted IQ4_NL weights: u = w + 128 in [1, 241]
    vpshufb     %zmm1, %zmm16, %zmm1

    // Load 64B Q8_1 qs: block 0 (32B @ +4) and block 1 (32B @ +40)
    vmovdqu     4(%rsi), %ymm2
    vmovdqu     40(%rsi), %ymm3
    vinserti64x4 $1, %ymm3, %zmm2, %zmm2

    // Signed x unsigned via vpdpbusd: exact int32 partial sums
    vpxord      %zmm4, %zmm4, %zmm4
    vpxord      %zmm5, %zmm5, %zmm5
    vpdpbusd    %zmm2, %zmm1, %zmm4               // sum(u * x)
    vpdpbusd    %zmm2, %zmm19, %zmm5              // sum(x)

    // Remove +128 bias: sum(w * x) = sum(u * x) - (sum(x) << 7)
    vpslld      $7, %zmm5, %zmm5
    vpsubd      %zmm5, %zmm4, %zmm4
    vcvtdq2ps   %zmm4, %zmm4                      // 16 floats

    // Load FP16 scales for block 0 and block 1, convert via vcvtph2ps
    movzwl      (%rdi), %eax                      // dw0
    movzwl      18(%rdi), %ecx                    // dw1
    shll        $16, %ecx
    orl         %ecx, %eax
    vmovd       %eax, %xmm6
    vcvtph2ps   %xmm6, %xmm6                      // [dw0, dw1, 0, 0]

    movzwl      (%rsi), %eax                      // dx0
    movzwl      36(%rsi), %ecx                    // dx1
    shll        $16, %ecx
    orl         %ecx, %eax
    vmovd       %eax, %xmm7
    vcvtph2ps   %xmm7, %xmm7                      // [dx0, dx1, 0, 0]

    vmulps      %xmm7, %xmm6, %xmm6               // [d0, d1, 0, 0]
    vpermps     %zmm6, %zmm17, %zmm6              // [d0*8, d1*8]
    vfmadd231ps %zmm6, %zmm4, %zmm0               // acc += scale * float(sumi)

    addq        $36, %rdi                         // 2 * 18B
    addq        $72, %rsi                         // 2 * 36B
    subq        $2, %rdx
    cmpq        $2, %rdx
    jae         .Liq4_loop2

    testq       %rdx, %rdx
    jz          .Liq4_reduce

.Liq4_tail:
    // Fold upper 256 bits of %zmm0 into %ymm0 BEFORE any YMM write to %ymm0
    vextractf64x4 $1, %zmm0, %ymm1
    vaddps      %ymm1, %ymm0, %ymm0

    // 1 remaining block (32 weights)
    vmovdqu     2(%rdi), %xmm1                    // b0.qs[0..15]
    vpsrld      $4, %xmm1, %xmm3
    vinserti128 $1, %xmm3, %ymm1, %ymm1           // [b0_lo, b0_hi]
    vpandd      %ymm18, %ymm1, %ymm1
    vpshufb     %ymm1, %ymm16, %ymm1              // u = w + 128

    vmovdqu     4(%rsi), %ymm2                    // x.qs[0..31]
    vpxor       %ymm4, %ymm4, %ymm4
    vpxor       %ymm5, %ymm5, %ymm5
    vpdpbusd    %ymm2, %ymm1, %ymm4               // sum(u * x)
    vpdpbusd    %ymm2, %ymm19, %ymm5              // sum(x)
    vpslld      $7, %ymm5, %ymm5
    vpsubd      %ymm5, %ymm4, %ymm4
    vcvtdq2ps   %ymm4, %ymm4

    movzwl      (%rdi), %eax                      // dw0
    movzwl      (%rsi), %ecx                      // dx0
    shll        $16, %ecx
    orl         %ecx, %eax
    vmovd       %eax, %xmm6
    vcvtph2ps   %xmm6, %xmm6                      // [dw0, dx0, 0, 0]
    vshufps     $0x55, %xmm6, %xmm6, %xmm7        // [dx0, ...]
    vmulss      %xmm7, %xmm6, %xmm6               // d0 = dw0 * dx0
    vbroadcastss %xmm6, %ymm6
    vfmadd231ps %ymm6, %ymm4, %ymm0
    jmp         .Liq4_reduce_ymm

.Liq4_reduce:
    // Horizontal sum of 16 floats in %zmm0 -> %xmm0
    vextractf64x4 $1, %zmm0, %ymm1
    vaddps      %ymm1, %ymm0, %ymm0
.Liq4_reduce_ymm:
    vextractf128 $1, %ymm0, %xmm1
    vaddps      %xmm1, %xmm0, %xmm0
    vmovhlps    %xmm0, %xmm0, %xmm1
    vaddps      %xmm1, %xmm0, %xmm0
    vshufps     $0x55, %xmm0, %xmm0, %xmm1
    vaddss      %xmm1, %xmm0, %xmm0

.Liq4_done:
    vzeroupper
    ret
    .size glimmer_asm_iq4nl_q8_dot_avx512, .-glimmer_asm_iq4nl_q8_dot_avx512

// ============================================================================
// extern "C" void glimmer_asm_q4k_gemv_4row_avx512(
//     const void* w_q4k_4rows,    // %rdi
//     const void* x_q8_1,         // %rsi
//     float* y_out4,              // %rdx
//     size_t n_superblocks,       // %rcx
//     size_t row_stride_bytes);   // %r8
//
// Computes 4 output rows simultaneously against ONE shared x_q8_1 vector,
// amortizing x_q8_1 loads and exact Q8_1 block sums 4x!
// ============================================================================
    .globl glimmer_asm_q4k_gemv_4row_avx512
    .type glimmer_asm_q4k_gemv_4row_avx512, @function
    .p2align 4
glimmer_asm_q4k_gemv_4row_avx512:
    testq       %rcx, %rcx
    jnz         .Lq4k_start
    // n_superblocks == 0: zero output 4 floats and return
    vxorps      %xmm0, %xmm0, %xmm0
    vmovups     %xmm0, (%rdx)
    vzeroupper
    ret

.Lq4k_start:
    // Save callee-saved GPRs
    pushq       %rbx
    pushq       %r12
    pushq       %r13
    pushq       %r14
    pushq       %r15

    // Row pointers: r12 = row0, r13 = row1, r14 = row2, r15 = row3
    movq        %rdi, %r12
    leaq        (%r12, %r8), %r13
    leaq        (%r13, %r8), %r14
    leaq        (%r14, %r8), %r15

    // Load constants into high ZMMs
    movl        $0x0F0F0F0F, %eax
    vpbroadcastd %eax, %zmm24                     // 0x0F nibble mask
    movl        $0x01010101, %eax
    vpbroadcastd %eax, %zmm25                     // 0x01 byte mask for sum(x)
    vmovdqa32   .Lq4k_perm_idx(%rip), %ymm26      // [0,4,1,5,2,6,3,7]

    // 4 scalar FP32 row accumulators
    vxorps      %xmm27, %xmm27, %xmm27            // acc[0]
    vxorps      %xmm28, %xmm28, %xmm28            // acc[1]
    vxorps      %xmm29, %xmm29, %xmm29            // acc[2]
    vxorps      %xmm30, %xmm30, %xmm30            // acc[3]

    .p2align 4
.Lq4k_sb_loop:
    // ------------------------------------------------------------------------
    // Load shared Q8_1 superblock (8 blocks x 36B = 288B) ONCE
    // ------------------------------------------------------------------------
    vmovdqu     4(%rsi), %ymm0                    // j=0 qs
    vmovdqu     40(%rsi), %ymm1                   // j=1 qs
    vinserti64x4 $1, %ymm1, %zmm0, %zmm16         // x01

    vmovdqu     76(%rsi), %ymm0                   // j=2 qs
    vmovdqu     112(%rsi), %ymm1                  // j=3 qs
    vinserti64x4 $1, %ymm1, %zmm0, %zmm17         // x23

    vmovdqu     148(%rsi), %ymm0                  // j=4 qs
    vmovdqu     184(%rsi), %ymm1                  // j=5 qs
    vinserti64x4 $1, %ymm1, %zmm0, %zmm18         // x45

    vmovdqu     220(%rsi), %ymm0                  // j=6 qs
    vmovdqu     256(%rsi), %ymm1                  // j=7 qs
    vinserti64x4 $1, %ymm1, %zmm0, %zmm19         // x67

    // Load 8 FP16 scales dx[0..7] -> ymm20 (8 floats)
    movzwl      (%rsi), %eax
    movzwl      36(%rsi), %ebx
    shll        $16, %ebx
    orl         %ebx, %eax
    vmovd       %eax, %xmm20
    movzwl      72(%rsi), %eax
    movzwl      108(%rsi), %ebx
    shll        $16, %ebx
    orl         %ebx, %eax
    vpinsrd     $1, %eax, %xmm20, %xmm20
    movzwl      144(%rsi), %eax
    movzwl      180(%rsi), %ebx
    shll        $16, %ebx
    orl         %ebx, %eax
    vpinsrd     $2, %eax, %xmm20, %xmm20
    movzwl      216(%rsi), %eax
    movzwl      252(%rsi), %ebx
    shll        $16, %ebx
    orl         %ebx, %eax
    vpinsrd     $3, %eax, %xmm20, %xmm20
    vcvtph2ps   %xmm20, %ymm20                    // dx[0..7]

    // Compute exact int32 sum_qx[0..7] once via vpdpbusd against 0x01
    vpxord      %zmm0, %zmm0, %zmm0
    vpxord      %zmm1, %zmm1, %zmm1
    vpxord      %zmm2, %zmm2, %zmm2
    vpxord      %zmm3, %zmm3, %zmm3
    vpdpbusd    %zmm16, %zmm25, %zmm0             // sum x01
    vpdpbusd    %zmm17, %zmm25, %zmm1             // sum x23
    vpdpbusd    %zmm18, %zmm25, %zmm2             // sum x45
    vpdpbusd    %zmm19, %zmm25, %zmm3             // sum x67

    // Reduce 4 ZMMs (8 sub-blocks x 8 dwords) -> ymm21 [s0,s1,s2,s3,s4,s5,s6,s7]
    vextracti64x4 $1, %zmm0, %ymm4                // odd 1
    vextracti64x4 $1, %zmm1, %ymm5                // odd 3
    vextracti64x4 $1, %zmm2, %ymm6                // odd 5
    vextracti64x4 $1, %zmm3, %ymm7                // odd 7

    vphaddd     %ymm1, %ymm0, %ymm0
    vphaddd     %ymm3, %ymm2, %ymm2
    vphaddd     %ymm2, %ymm0, %ymm0
    vextracti128 $1, %ymm0, %xmm1
    vpaddd      %xmm1, %xmm0, %xmm0               // [s0,s2,s4,s6]

    vphaddd     %ymm5, %ymm4, %ymm4
    vphaddd     %ymm7, %ymm6, %ymm6
    vphaddd     %ymm6, %ymm4, %ymm4
    vextracti128 $1, %ymm4, %xmm5
    vpaddd      %xmm5, %xmm4, %xmm4               // [s1,s3,s5,s7]

    vinserti128 $1, %xmm4, %ymm0, %ymm0           // [s0,s2,s4,s6,s1,s3,s5,s7]
    vpermd      %ymm0, %ymm26, %ymm21             // [s0,s1,s2,s3,s4,s5,s6,s7]
    vcvtdq2ps   %ymm21, %ymm21                    // float(sum_qx[0..7])
    vmulps      %ymm20, %ymm21, %ymm21            // dx[j] * sum_qx[j]

    // Macro-like inline processing for rows 0..3 using %rbx as current row ptr
    // --- ROW 0 ---
    movq        %r12, %rbx
    jmp         .Lq4k_row0_entry

.Lq4k_row0_ret:
    vaddss      %xmm0, %xmm27, %xmm27
    movq        %r13, %rbx
    movl        $1, %r9d
    jmp         .Lq4k_row_body
.Lq4k_row1_ret:
    vaddss      %xmm0, %xmm28, %xmm28
    movq        %r14, %rbx
    movl        $2, %r9d
    jmp         .Lq4k_row_body
.Lq4k_row2_ret:
    vaddss      %xmm0, %xmm29, %xmm29
    movq        %r15, %rbx
    movl        $3, %r9d
    jmp         .Lq4k_row_body
.Lq4k_row3_ret:
    vaddss      %xmm0, %xmm30, %xmm30

    addq        $144, %r12
    addq        $144, %r13
    addq        $144, %r14
    addq        $144, %r15
    addq        $288, %rsi
    decq        %rcx
    jnz         .Lq4k_sb_loop

    // Store 4 output floats
    vmovss      %xmm27, 0(%rdx)
    vmovss      %xmm28, 4(%rdx)
    vmovss      %xmm29, 8(%rdx)
    vmovss      %xmm30, 12(%rdx)

    popq        %r15
    popq        %r14
    popq        %r13
    popq        %r12
    popq        %rbx
    vzeroupper
    ret

.Lq4k_row0_entry:
    xorl        %r9d, %r9d
.Lq4k_row_body:
    // Decode 8 scales (sc[0..7]) and 8 mins (m[0..7]) from %rbx + 4
    movl        4(%rbx), %eax                     // s03
    movl        8(%rbx), %r10d                    // s47
    movl        12(%rbx), %r11d                   // s8b

    // sc_lo = s03 & 0x3F3F3F3F, sc_hi = (s8b & 0x0F0F0F0F) | ((s03 & 0xC0C0C0C0) >> 2)
    movl        %eax, %edi
    andl        $0x3F3F3F3F, %edi                 // sc_lo
    andl        $0xC0C0C0C0, %eax
    shrl        $2, %eax
    movl        %r11d, %r8d
    andl        $0x0F0F0F0F, %r8d
    orl         %eax, %r8d                        // sc_hi
    shlq        $32, %r8
    orq         %r8, %rdi
    vmovq       %rdi, %xmm8
    vpmovzxbd   %xmm8, %ymm8
    vcvtdq2ps   %ymm8, %ymm8                      // sc[0..7]

    // m_lo = s47 & 0x3F3F3F3F, m_hi = ((s8b >> 4) & 0x0F0F0F0F) | ((s47 & 0xC0C0C0C0) >> 2)
    movl        %r10d, %edi
    andl        $0x3F3F3F3F, %edi                 // m_lo
    andl        $0xC0C0C0C0, %r10d
    shrl        $2, %r10d
    shrl        $4, %r11d
    andl        $0x0F0F0F0F, %r11d
    orl         %r10d, %r11d                      // m_hi
    shlq        $32, %r11
    orq         %r11, %rdi
    vmovq       %rdi, %xmm9
    vpmovzxbd   %xmm9, %ymm9
    vcvtdq2ps   %ymm9, %ymm9                      // m[0..7]

    // Load 4 x 32B Q4_K qs and split nibbles -> 4 ZMMs
    vmovdqu     16(%rbx), %ymm0
    vpsrld      $4, %ymm0, %ymm1
    vinserti64x4 $1, %ymm1, %zmm0, %zmm0
    vpandd      %zmm24, %zmm0, %zmm0              // q01

    vmovdqu     48(%rbx), %ymm1
    vpsrld      $4, %ymm1, %ymm2
    vinserti64x4 $1, %ymm2, %zmm1, %zmm1
    vpandd      %zmm24, %zmm1, %zmm1              // q23

    vmovdqu     80(%rbx), %ymm2
    vpsrld      $4, %ymm2, %ymm3
    vinserti64x4 $1, %ymm3, %zmm2, %zmm2
    vpandd      %zmm24, %zmm2, %zmm2              // q45

    vmovdqu     112(%rbx), %ymm3
    vpsrld      $4, %ymm3, %ymm4
    vinserti64x4 $1, %ymm4, %zmm3, %zmm3
    vpandd      %zmm24, %zmm3, %zmm3              // q67

    // vpdpbusd: unsigned q [0,15] x signed x [-128,127] -> int32
    vpxord      %zmm4, %zmm4, %zmm4
    vpxord      %zmm5, %zmm5, %zmm5
    vpxord      %zmm6, %zmm6, %zmm6
    vpxord      %zmm7, %zmm7, %zmm7
    vpdpbusd    %zmm16, %zmm0, %zmm4              // dot01
    vpdpbusd    %zmm17, %zmm1, %zmm5              // dot23
    vpdpbusd    %zmm18, %zmm2, %zmm6              // dot45
    vpdpbusd    %zmm19, %zmm3, %zmm7              // dot67

    // Reduce 4 ZMMs -> ymm4 [dot0..dot7]
    vextracti64x4 $1, %zmm4, %ymm0                // odd 1
    vextracti64x4 $1, %zmm5, %ymm1                // odd 3
    vextracti64x4 $1, %zmm6, %ymm2                // odd 5
    vextracti64x4 $1, %zmm7, %ymm3                // odd 7

    vphaddd     %ymm5, %ymm4, %ymm4
    vphaddd     %ymm7, %ymm6, %ymm6
    vphaddd     %ymm6, %ymm4, %ymm4
    vextracti128 $1, %ymm4, %xmm5
    vpaddd      %xmm5, %xmm4, %xmm4               // [d0,d2,d4,d6]

    vphaddd     %ymm1, %ymm0, %ymm0
    vphaddd     %ymm3, %ymm2, %ymm2
    vphaddd     %ymm2, %ymm0, %ymm0
    vextracti128 $1, %ymm0, %xmm1
    vpaddd      %xmm1, %xmm0, %xmm0               // [d1,d3,d5,d7]

    vinserti128 $1, %xmm0, %ymm4, %ymm4           // [d0,d2,d4,d6,d1,d3,d5,d7]
    vpermd      %ymm4, %ymm26, %ymm4              // [dot0..dot7]
    vcvtdq2ps   %ymm4, %ymm4

    // sum_pos = dot(sc * dx, dot_qx_qw)
    vmulps      %ymm20, %ymm8, %ymm8              // sc * dx
    vmulps      %ymm8, %ymm4, %ymm4
    vextractf128 $1, %ymm4, %xmm5
    vaddps      %xmm5, %xmm4, %xmm4
    vmovhlps    %xmm4, %xmm4, %xmm5
    vaddps      %xmm5, %xmm4, %xmm4
    vshufps     $0x55, %xmm4, %xmm4, %xmm5
    vaddss      %xmm5, %xmm4, %xmm4               // sum_pos

    // sum_neg = dot(m, dx * sum_qx)
    vmulps      %ymm21, %ymm9, %ymm9
    vextractf128 $1, %ymm9, %xmm5
    vaddps      %xmm5, %xmm9, %xmm9
    vmovhlps    %xmm9, %xmm9, %xmm5
    vaddps      %xmm5, %xmm9, %xmm9
    vshufps     $0x55, %xmm9, %xmm9, %xmm5
    vaddss      %xmm5, %xmm9, %xmm9               // sum_neg

    // Convert d and dmin from FP16 -> FP32 and compute d * sum_pos - dmin * sum_neg
    movl        (%rbx), %eax                      // low16=d, high16=dmin
    vmovd       %eax, %xmm0
    vcvtph2ps   %xmm0, %xmm0                      // [d, dmin, 0, 0]
    vshufps     $0x55, %xmm0, %xmm0, %xmm1        // [dmin, ...]
    vmulss      %xmm4, %xmm0, %xmm0               // d * sum_pos
    vfnmadd231ss %xmm9, %xmm1, %xmm0              // d * sum_pos - dmin * sum_neg

    // Dispatch return to appropriate row accumulator
    cmpl        $0, %r9d
    je          .Lq4k_row0_ret
    cmpl        $1, %r9d
    je          .Lq4k_row1_ret
    cmpl        $2, %r9d
    je          .Lq4k_row2_ret
    jmp         .Lq4k_row3_ret

    .size glimmer_asm_q4k_gemv_4row_avx512, .-glimmer_asm_q4k_gemv_4row_avx512

    .section .note.GNU-stack,"",@progbits
#endif
