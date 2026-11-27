// Output-Stationary PE with single-cycle SEU fault injection. See
// pe_ws_faulty.v for the inject-port contract and the SEU model. Here `a_reg`
// streams RIGHT, `b_reg` streams DOWN, and `psum_reg` is the LOCAL accumulator.
//
//   register = 2'b00 (INPUT)  -> a_reg (streaming right): forwarded activation
//       flipped for one cycle; overwritten by a_in next cycle. The injecting
//       PE's own MAC reads a_in (golden) -> corruption reaches only the right PE.
//   register = 2'b01 (WEIGHT) -> b_reg (streaming down): forwarded weight flipped
//       for one cycle; overwritten by b_in next cycle.
//   register = 2'b10 (PSUM)   -> psum_reg (local accumulator): a single MSB flip
//       is applied ONCE to the accumulated value, then rides forward through the
//       running sum into exactly one output element C[r,c]. The accumulator is
//       rewritten every cycle (a*b + psum_reg), so this is a single event whose
//       error legitimately propagates into the result -- NOT a held flip.
//
// `clear` synchronously zeros the regs (acts like rst); no MAC happens then, so
// we never inject during a clear cycle. One always block (legacy pitfall 1).
// inject_enable=0 == pe_os.v exactly.

`timescale 1ns/1ps
`default_nettype none

module pe_os_faulty #(
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32,
    parameter integer PE_R     = 0,
    parameter integer PE_C     = 0
) (
    input  wire                            clk,
    input  wire                            rst,
    input  wire                            clear,
    input  wire signed [IN_BITS-1:0]       a_in,
    input  wire signed [IN_BITS-1:0]       b_in,
    output wire signed [IN_BITS-1:0]       a_out,
    output wire signed [IN_BITS-1:0]       b_out,
    output wire signed [ACC_BITS-1:0]      psum_out,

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

    reg signed [IN_BITS-1:0]  a_reg;
    reg signed [IN_BITS-1:0]  b_reg;
    reg signed [ACC_BITS-1:0] psum_reg;

    assign a_out    = a_reg;
    assign b_out    = b_reg;
    assign psum_out = psum_reg;

    wire inject_now = inject_enable
                   && (cycle_idx == inject_cycle)
                   && (PE_R == inject_pe_r)
                   && (PE_C == inject_pe_c);

    wire signed [IN_BITS-1:0]  mask_a = (inject_now && inject_register == REG_INPUT)
        ? {1'b1, {(IN_BITS-1){1'b0}}} : {IN_BITS{1'b0}};
    wire signed [IN_BITS-1:0]  mask_b = (inject_now && inject_register == REG_WEIGHT)
        ? {1'b1, {(IN_BITS-1){1'b0}}} : {IN_BITS{1'b0}};
    wire signed [ACC_BITS-1:0] mask_p = (inject_now && inject_register == REG_PSUM)
        ? {1'b1, {(ACC_BITS-1){1'b0}}} : {ACC_BITS{1'b0}};

    // Local accumulate on golden operands; PSUM SEU flips the result once.
    wire signed [ACC_BITS-1:0] prod;
    pe_mul #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_mul (.a(a_in), .b(b_in), .p(prod));

    wire signed [ACC_BITS-1:0] mac = prod + $signed(psum_reg);

    always @(posedge clk) begin
        if (rst || clear) begin
            a_reg    <= {IN_BITS{1'b0}};
            b_reg    <= {IN_BITS{1'b0}};
            psum_reg <= {ACC_BITS{1'b0}};
        end else begin
            a_reg    <= a_in ^ mask_a;    // INPUT: 1-cycle flip on the forwarded activation
            b_reg    <= b_in ^ mask_b;    // WEIGHT: 1-cycle flip on the forwarded weight
            psum_reg <= mac ^ mask_p;     // PSUM: single MSB flip baked once into the accumulator
        end
    end

endmodule

`default_nettype wire
