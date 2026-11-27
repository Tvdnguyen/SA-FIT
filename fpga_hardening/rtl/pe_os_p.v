// Output-stationary PE with one protection scheme for the whole PE, for synthesis.
//
// Cycle behaviour is that of pe_os_h; KIND as in pe_ws_p. Under ICECS the check
// sits on the accumulator output, so it acts when the chunk is drained.
`timescale 1ns/1ps
`default_nettype none

module pe_os_p #(
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32,
    parameter integer KIND     = 0
) (
    input  wire                       clk,
    input  wire                       rst,
    input  wire                       clear,
    input  wire signed [IN_BITS-1:0]  a_in,
    input  wire signed [IN_BITS-1:0]  b_in,
    input  wire signed [ACC_BITS-1:0] rc_min,
    input  wire signed [ACC_BITS-1:0] rc_max,
    output wire signed [IN_BITS-1:0]  a_out,
    output wire signed [IN_BITS-1:0]  b_out,
    output wire signed [ACC_BITS-1:0] psum_out,
    output wire                       err
);

    wire signed [IN_BITS-1:0]  a_q;
    wire signed [IN_BITS-1:0]  b_q;
    wire signed [ACC_BITS-1:0] psum_q;

    wire signed [ACC_BITS-1:0] prod;
    pe_mul #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_mul (.a(a_in), .b(b_in), .p(prod));

    wire                       zero   = rst || clear;
    wire signed [IN_BITS-1:0]  a_d    = zero ? {IN_BITS{1'b0}}  : a_in;
    wire signed [IN_BITS-1:0]  b_d    = zero ? {IN_BITS{1'b0}}  : b_in;
    wire signed [ACC_BITS-1:0] psum_d = zero ? {ACC_BITS{1'b0}} : prod + $signed(psum_q);

    generate
        if (KIND == 2) begin : g_dmr
            wire e_a, e_b, e_p;
            dreg #(.W(IN_BITS))  u_a (.clk(clk), .d(a_d),    .q(a_q),    .err(e_a));
            dreg #(.W(IN_BITS))  u_b (.clk(clk), .d(b_d),    .q(b_q),    .err(e_b));
            dreg #(.W(ACC_BITS)) u_p (.clk(clk), .d(psum_d), .q(psum_q), .err(e_p));
            assign err = e_a | e_b | e_p;
        end else begin : g_h
            localparam [IN_BITS-1:0]  HI = (KIND == 1) ? {IN_BITS{1'b1}}  : {IN_BITS{1'b0}};
            localparam [ACC_BITS-1:0] HP = (KIND == 1) ? {ACC_BITS{1'b1}} : {ACC_BITS{1'b0}};
            hreg #(.W(IN_BITS),  .HARD(HI)) u_a (.clk(clk), .d(a_d),    .q(a_q));
            hreg #(.W(IN_BITS),  .HARD(HI)) u_b (.clk(clk), .d(b_d),    .q(b_q));
            hreg #(.W(ACC_BITS), .HARD(HP)) u_p (.clk(clk), .d(psum_d), .q(psum_q));
            assign err = 1'b0;
        end
        if (KIND == 3) begin : g_icecs
            wire outside = (psum_q < rc_min) || (psum_q > rc_max);
            assign psum_out = outside ? {ACC_BITS{1'b0}} : psum_q;
        end else begin : g_pass
            assign psum_out = psum_q;
        end
    endgenerate

    assign a_out = a_q;
    assign b_out = b_q;

endmodule

`default_nettype wire
