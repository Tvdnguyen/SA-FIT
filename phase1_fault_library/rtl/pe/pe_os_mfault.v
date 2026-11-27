// Output-Stationary PE with single-event multi-register injection.
//
// One event, one cycle: when `inj` is high the PE applies an XOR mask to each
// of its three registers (m0 -> a_reg, m1 -> b_reg, m2 -> psum_reg) and
// replaces the incoming operand wires for that cycle: s_en[0] puts s0 on a_in,
// s_en[1] puts s1 on b_in. A wire replacement models a single-event transient
// that the multiplier reads and the forwarding register latches in the same
// cycle, so one strike corrupts psum_reg and a_reg (or b_reg) together.
//
// Register semantics follow pe_os_faulty.v: a_reg and b_reg are rewritten from
// independent sources on the next cycle, and a psum_reg flip stays in the
// accumulator. With inj low the PE is bit-identical to pe_os.v; with one MSB
// mask it is bit-identical to pe_os_faulty.v.

`timescale 1ns/1ps
`default_nettype none

module pe_os_mfault #(
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32
) (
    input  wire                            clk,
    input  wire                            rst,
    input  wire                            clear,
    input  wire signed [IN_BITS-1:0]       a_in,
    input  wire signed [IN_BITS-1:0]       b_in,
    output wire signed [IN_BITS-1:0]       a_out,
    output wire signed [IN_BITS-1:0]       b_out,
    output wire signed [ACC_BITS-1:0]      psum_out,

    input  wire                            inj,
    input  wire        [IN_BITS-1:0]       m0,
    input  wire        [IN_BITS-1:0]       m1,
    input  wire        [ACC_BITS-1:0]      m2,
    input  wire        [1:0]               s_en,
    input  wire signed [IN_BITS-1:0]       s0,
    input  wire signed [IN_BITS-1:0]       s1
);

    reg signed [IN_BITS-1:0]  a_reg;
    reg signed [IN_BITS-1:0]  b_reg;
    reg signed [ACC_BITS-1:0] psum_reg;

    assign a_out    = a_reg;
    assign b_out    = b_reg;
    assign psum_out = psum_reg;

    wire [IN_BITS-1:0]  mask_a = inj ? m0 : {IN_BITS{1'b0}};
    wire [IN_BITS-1:0]  mask_b = inj ? m1 : {IN_BITS{1'b0}};
    wire [ACC_BITS-1:0] mask_p = inj ? m2 : {ACC_BITS{1'b0}};

    wire signed [IN_BITS-1:0]  a_eff = (inj && s_en[0]) ? s0 : a_in;
    wire signed [IN_BITS-1:0]  b_eff = (inj && s_en[1]) ? s1 : b_in;

    wire signed [ACC_BITS-1:0] prod;
    pe_mul #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_mul (.a(a_eff), .b(b_eff), .p(prod));

    wire signed [ACC_BITS-1:0] mac = prod + $signed(psum_reg);

    always @(posedge clk) begin
        if (rst || clear) begin
            a_reg    <= {IN_BITS{1'b0}};
            b_reg    <= {IN_BITS{1'b0}};
            psum_reg <= {ACC_BITS{1'b0}};
        end else begin
            a_reg    <= a_eff ^ mask_a;
            b_reg    <= b_eff ^ mask_b;
            psum_reg <= mac ^ mask_p;
        end
    end

endmodule

`default_nettype wire
