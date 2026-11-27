// Weight-Stationary PE with single-event multi-register injection.
//
// One event, one cycle: when `inj` is high the PE applies an XOR mask to each
// of its three registers (m0 -> a_reg, m1 -> w_reg, m2 -> psum_reg) and, if
// s_en[0] is set, replaces the incoming operand wire a_in by s0 for that cycle.
// The wire replacement models a single-event transient on a_in that the
// multiplier reads and a_reg latches in the same cycle, so one strike corrupts
// psum_reg (through the product) and a_reg together. s_en[1] is unused here:
// w_in is a load-only path in WS.
//
// Register semantics follow pe_ws_faulty.v: a_reg and psum_reg are rewritten
// from independent sources on the next compute cycle, w_reg keeps a stored flip
// until the next w_load, and the strike-cycle MAC consumes the flipped weight
// (variant A). With inj low, or all masks zero and s_en zero, the PE is
// bit-identical to pe_ws.v; with one MSB mask it is bit-identical to
// pe_ws_faulty.v.

`timescale 1ns/1ps
`default_nettype none

module pe_ws_mfault #(
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32
) (
    input  wire                            clk,
    input  wire                            rst,
    input  wire                            w_load,
    input  wire signed [IN_BITS-1:0]       w_in,
    input  wire signed [IN_BITS-1:0]       a_in,
    input  wire signed [ACC_BITS-1:0]      psum_in,
    output wire signed [IN_BITS-1:0]       a_out,
    output wire signed [ACC_BITS-1:0]      psum_out,

    input  wire                            inj,
    input  wire        [IN_BITS-1:0]       m0,
    input  wire        [IN_BITS-1:0]       m1,
    input  wire        [ACC_BITS-1:0]      m2,
    input  wire        [1:0]               s_en,
    input  wire signed [IN_BITS-1:0]       s0,
    input  wire signed [IN_BITS-1:0]       s1
);

    reg signed [IN_BITS-1:0]  w_reg;
    reg signed [IN_BITS-1:0]  a_reg;
    reg signed [ACC_BITS-1:0] psum_reg;

    assign a_out    = a_reg;
    assign psum_out = psum_reg;

    wire [IN_BITS-1:0]  mask_a = inj ? m0 : {IN_BITS{1'b0}};
    wire [IN_BITS-1:0]  mask_w = inj ? m1 : {IN_BITS{1'b0}};
    wire [ACC_BITS-1:0] mask_p = inj ? m2 : {ACC_BITS{1'b0}};

    wire signed [IN_BITS-1:0]  a_eff = (inj && s_en[0]) ? s0 : a_in;
    wire signed [IN_BITS-1:0]  w_eff = w_reg ^ mask_w;

    wire signed [ACC_BITS-1:0] prod;
    pe_mul #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_mul (.a(a_eff), .b(w_eff), .p(prod));

    wire signed [ACC_BITS-1:0] mac = prod + $signed(psum_in);

    always @(posedge clk) begin
        if (rst) begin
            w_reg    <= {IN_BITS{1'b0}};
            a_reg    <= {IN_BITS{1'b0}};
            psum_reg <= {ACC_BITS{1'b0}};
        end else if (w_load) begin
            w_reg    <= w_in;
            a_reg    <= {IN_BITS{1'b0}};
            psum_reg <= {ACC_BITS{1'b0}};
        end else begin
            a_reg    <= a_eff ^ mask_a;
            w_reg    <= w_reg ^ mask_w;
            psum_reg <= mac ^ mask_p;
        end
    end

endmodule

`default_nettype wire
