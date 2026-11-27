// Weight-Stationary PE with storage-cell SEU fault injection (Algorithm 2).
// Governed by docs/seu_injection_guideline.md (SEU-INJ-SPEC-2.1), R2/R6/R13-R18.
//
// FAULT MODEL (R2). A Single Event Upset changes the STORED STATE of a bistable
// flip-flop at one clock cycle tau. "Single event" constrains the CAUSE -- one
// particle, one register, one PE, one bit, one cycle -- NOT the duration of the
// erroneous state. A struck cell's cross-coupled inverters actively hold the new
// value; nothing inside the cell restores it.
//
// PERSISTENCE INVARIANT (R6). After a strike of mask m into register Q at cycle
// tau, Q(t) = Q_golden(t) ^ m for every t up to and including the last cycle
// before Q is next written from a source INDEPENDENT of Q's own corrupted value;
// from that write onward Q(t) = Q_golden(t). "Independent" means the write-data
// expression does not reference Q. Concretely here:
//     a_reg    <= a_in           independent (upstream/testbench)  -> restores
//     w_reg    <= w_in  (w_load) independent                       -> restores
//     rst branch (<= 0)          independent constant              -> restores
//     w_reg    <= w_reg          recirculation of the struck cell  -> does NOT
//
//   register = 2'b00 (INPUT)  -> a_reg (streaming right): rewritten from a_in
//       every compute posedge, so the upset is exposed for one cycle and reaches
//       only the right neighbour. Support: a short streak bounded by this PE's
//       downstream fan-out.
//   register = 2'b01 (WEIGHT) -> w_reg (HELD for the whole tile): the flip is
//       STORED and persists until the next w_load. Every remaining MAC of the
//       tile consumes the corrupted weight, so the support is a GEMM
//       column_group {(m, PE_C) : m_tau <= m < MT} whose length decays linearly
//       with the strike cycle. This inverts the 2026-06-21 rework, which flipped
//       only the combinational read copy and left the cell golden -- that is a
//       Single Event TRANSIENT on the operand read path (R3), out of scope.
//   register = 2'b10 (PSUM)   -> psum_reg (streaming down): rewritten from
//       mac(a_in, w, psum_in) every compute posedge; psum_in is independent.
//       Support: the single output cell of the strike-cycle MAC.
//
// D1 = VARIANT A (R13), identical in pe_is_faulty.v and mirrored in routing.py:
// the strike-cycle MAC ALSO consumes the corrupted operand (w_eff), so the
// support starts at m_tau itself, not m_tau+1. Variant B would make every
// M_TILE=1 Linear weight fault unobservable.
//
// V_fault = V_gold ^ (1 << (Bw-1))  (proposal 3.1.2). One always block (legacy
// pitfall 1). With inject_enable=0 behaviour is bit-identical to pe_ws.v (AP5).

`timescale 1ns/1ps
`default_nettype none

module pe_ws_faulty #(
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32,
    parameter integer PE_R     = 0,
    parameter integer PE_C     = 0
) (
    input  wire                            clk,
    input  wire                            rst,
    input  wire                            w_load,
    input  wire signed [IN_BITS-1:0]       w_in,
    input  wire signed [IN_BITS-1:0]       a_in,
    input  wire signed [ACC_BITS-1:0]      psum_in,
    output wire signed [IN_BITS-1:0]       a_out,
    output wire signed [ACC_BITS-1:0]      psum_out,

    // Fault injection control (broadcast to every PE; each PE self-selects).
    input  wire        [31:0]              cycle_idx,
    input  wire                            inject_enable,
    input  wire        [31:0]              inject_cycle,
    input  wire        [15:0]              inject_pe_r,
    input  wire        [15:0]              inject_pe_c,
    input  wire        [1:0]               inject_register
);

    localparam [1:0] REG_INPUT  = 2'd0;
    localparam [1:0] REG_WEIGHT = 2'd1;
    localparam [1:0] REG_PSUM   = 2'd2;

    reg signed [IN_BITS-1:0]  w_reg;
    reg signed [IN_BITS-1:0]  a_reg;
    reg signed [ACC_BITS-1:0] psum_reg;

    assign a_out    = a_reg;
    assign psum_out = psum_reg;

    // This PE participates in injection iff its hard-coded (PE_R, PE_C) matches.
    wire inject_now = inject_enable
                   && (cycle_idx == inject_cycle)
                   && (PE_R == inject_pe_r)
                   && (PE_C == inject_pe_c);

    // MSB-flip masks, non-zero only on the inject cycle for the targeted register.
    wire signed [IN_BITS-1:0]  mask_a = (inject_now && inject_register == REG_INPUT)
        ? {1'b1, {(IN_BITS-1){1'b0}}} : {IN_BITS{1'b0}};
    wire signed [IN_BITS-1:0]  mask_w = (inject_now && inject_register == REG_WEIGHT)
        ? {1'b1, {(IN_BITS-1){1'b0}}} : {IN_BITS{1'b0}};
    wire signed [ACC_BITS-1:0] mask_p = (inject_now && inject_register == REG_PSUM)
        ? {1'b1, {(ACC_BITS-1){1'b0}}} : {ACC_BITS{1'b0}};

    // WEIGHT SEU, Variant A (R13): the strike-cycle MAC consumes the flipped
    // operand. On every other cycle mask_w is zero, so w_eff == w_reg -- which
    // is why the same expression serves the strike cycle and, via the stored
    // flip below, every later cycle of the hold.
    wire signed [IN_BITS-1:0]  w_eff = w_reg ^ mask_w;

    wire signed [ACC_BITS-1:0] prod;
    pe_mul #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_mul (.a(a_in), .b(w_eff), .p(prod));

    wire signed [ACC_BITS-1:0] mac = prod + $signed(psum_in);

    always @(posedge clk) begin
        if (rst) begin
            w_reg    <= {IN_BITS{1'b0}};
            a_reg    <= {IN_BITS{1'b0}};
            psum_reg <= {ACC_BITS{1'b0}};
        end else if (w_load) begin
            // R15: the load MUST stay unmasked -- it is the restoring
            // independent write. Masking it would model a strike on the load
            // datapath, a different fault class (AP3).
            w_reg    <= w_in;
            a_reg    <= {IN_BITS{1'b0}};
            psum_reg <= {ACC_BITS{1'b0}};
        end else begin
            a_reg    <= a_in ^ mask_a;    // INPUT: streaming SEU, overwritten from a_in next cycle
            w_reg    <= w_reg ^ mask_w;   // WEIGHT: SEU stored; persists until the next w_load
            psum_reg <= mac ^ mask_p;     // PSUM: streaming SEU, overwritten from psum_in next cycle
        end
    end

endmodule

`default_nettype wire
